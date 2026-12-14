"""Online KV writeback protocol, using the real v5 worker and SystemC device."""
import argparse
import csv
from io import StringIO
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from v5ir.hardware import PAGE, RequestMemory, add_hardware_args, from_args, hardware
from v5ir.ir import Unsupported
from v5ir.session import ReplayPolicy, Session


def header(mode, *, pages=16, tx=1, through=False, static=False, **settings):
    profile = hardware({"hybrid":dict(kv_writeback=mode, hbf_capacity_B=pages*PAGE,
                                      tx_capacity_B=tx*PAGE, device_credits=1, **settings)})
    s = Session("direct" if static else "local",hardware=profile,
                policy=ReplayPolicy(store_policy="through" if through else "writeback"))
    if static:
        s.allocate("weights",2048,external=True,source=True)
    pair = [s.allocate("kv."+t,4096) for t in ("k","v")]
    model = SimpleNamespace(layers=1, tokens=4,limit=0, persistent=[({},pair)])
    s.budget=RequestMemory(s,model)
    buf=StringIO()
    s.header(buf,s.budget.limit,1,1,0)
    return buf.getvalue()


def kernel(store, slots, *, static=False):
    roles=["K","V"]
    kind="STORE" if store else "LOAD"
    lines=[f"kv{kind} variable 1 2"]
    for i,name in enumerate(roles):
        lines.append(f"{name} {8192*i+static*PAGE} 8192 {i+1+static} {int(store)}")
    lines.extend(["1 1 2","0 0 0"])
    for i,name in enumerate(roles):
        lines.append(f"0 {kind} {name} 0 0 0 {len(slots)}")
        for slot in slots:
            lines.append(f"{8192*i+static*PAGE+slot*2048} 2048 1 0")
    return "\n".join(lines)+"\n"


def save(*slots, static=False):
    return "K "+str(len(slots))+" "+" ".join(map(str,slots))+"\n1\n"+kernel(True,slots,static=static)


class WriteConfig(unittest.TestCase):
    def test_mode(self):
        parser=argparse.ArgumentParser()
        add_hardware_args(parser)
        self.assertEqual(from_args(parser.parse_args([]))["hybrid"]["tx_capacity_B"],0)
        b=from_args(parser.parse_args(["--kv-writeback"]))["hybrid"]
        self.assertEqual((b["kv_writeback"],b["tx_capacity_B"]),("save",32*PAGE))
        self.assertEqual(b["sram_capacity_B"],b["lhb_capacity_B"]+b["rx_capacity_B"]+32*PAGE)
        self.assertEqual(hardware({"hybrid":b})["hybrid"],b)

    def test_scheduler_receipt(self):
        from v5ir.live import WRITE_TOTALS, write_summary
        result=dict(kv_writeback="staged",peak_tx_B=PAGE,hbf_used_B=PAGE,**dict.fromkeys(WRITE_TOTALS,0))
        metrics=dict(**result,requests=2,steps=3)
        self.assertEqual(write_summary(result,metrics),result)
        self.assertEqual(write_summary({},{"requests":1}),{})
        metrics["hbf_write_B"]=PAGE
        with self.assertRaises(Unsupported):
            write_summary(result,metrics)

    def test_invalid(self):
        for data in [dict(kv_writeback="bad"), dict(tx_capacity_B=PAGE),
                     dict(kv_writeback="save",tx_capacity_B=33),
                     dict(kv_writeback="save",tx_capacity_B=0),
                     dict(kv_writeback="save",sram_capacity_B=PAGE)]:
            with self.subTest(data=data),self.assertRaises(Unsupported):
                hardware({"hybrid":data})
        with self.assertRaises(Unsupported):
            header("direct",lhb_capacity_B=0)
        with self.assertRaises(Unsupported):
            header("staged",replica_capacity_B=0)


@unittest.skipUnless(os.getenv("V5_WORKER"),"set V5_WORKER for real SDK write tests")
class OnlineKV(unittest.TestCase):
    def replay(self,mode,body,error=None,**options):
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            (out/"plan.txt").write_text(header(mode,**options))
            p=subprocess.run([os.environ["V5_WORKER"],"--stream"],cwd=out,input=body+"0\n",
                             text=True,capture_output=True,timeout=30)
            def rows(name):
                with (out/name).open() as f:
                    return [{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)]
            if error:
                self.assertNotEqual(p.returncode,0)
                self.assertIn(error,p.stderr)
                self.assertFalse(rows("kv_pages.csv"))
                return
            self.assertEqual(p.returncode,0,p.stderr)
            return rows("summary.csv"),rows("kv_pages.csv")

    def test_clean_save_and_tx_credit(self):
        rows,pages=self.replay("save",save(3,0,1)+"1\n"+kernel(False,[0,1,3]))
        first,read=rows
        self.assertEqual(first["kv_valid_B"],3*PAGE)
        self.assertEqual(first["kv_clean_B"],3*PAGE)
        self.assertEqual(first["l2_dirty_B"],0)
        self.assertEqual(first["peak_tx_B"],PAGE)
        for k in ("hbf_write_B","tx_read_B","tx_write_B","writeback_hbm_read_B"):
            self.assertEqual(first[k],4*PAGE)
        self.assertEqual([x["valid_half_mask"] for x in pages],[3,2,3,2])
        for a,b in zip(pages,pages[1:]):
            self.assertLessEqual(a["ack_fs"],b["begin_fs"])
        self.assertTrue(all(x["begin_fs"]<=x["ack_fs"]<=x["published_fs"] for x in pages))
        self.assertEqual(read["hbf_read_B"],0)
        self.assertEqual(read["hit_B"],3*PAGE)

    def test_paths_and_page_versions(self):
        body=save(0)+save(1)+"1\n"+kernel(False,[0,1])
        for mode,key in [("direct","lhb_read_B"),("staged","replica_read_B")]:
            with self.subTest(mode=mode):
                rows,pages=self.replay(mode,body,tx=2,pages=4)
                self.assertEqual([x["hbf_page"] for x in pages],[0,PAGE,2*PAGE,3*PAGE])
                self.assertEqual([x["valid_half_mask"] for x in pages],[1,1,2,2])
                self.assertEqual(rows[-1]["kv_remote_load_B"],2*PAGE)
                self.assertEqual(rows[-1][key],2*PAGE)
                self.assertEqual(rows[-1]["hbf_read_B"],4*PAGE)
                self.assertEqual(rows[0]["peak_tx_B"],2*PAGE)

    def test_slot_reuse_and_fresh_visibility(self):
        body=save(0,1)+"K 1 0\n2\n"+kernel(True,[0])+kernel(False,[0,1])+"1\n"+kernel(False,[0])
        rows,pages=self.replay("direct",body)
        self.assertEqual(rows[2]["kv_remote_load_B"],PAGE)
        self.assertEqual(rows[2]["hbf_read_B"],2*PAGE)
        self.assertEqual(rows[3]["kv_remote_load_B"],PAGE)
        self.assertEqual(rows[3]["hbf_read_B"],2*PAGE)
        self.assertEqual(len(pages),4)

    def test_split_one_load_across_old_and_current_slots(self):
        both=kernel(False,[0]).replace("2048 1 0","4096 1 0")
        body=save(0)+"K 1 1\n2\n"+kernel(True,[1])+both
        rows,_=self.replay("direct",body)
        self.assertEqual(rows[2]["read_B"],2*PAGE)
        self.assertEqual(rows[2]["hit_B"],PAGE)
        self.assertEqual(rows[2]["kv_remote_load_B"],PAGE)
        self.assertEqual(rows[2]["hbf_read_B"],2*PAGE)

    def test_static_sources_and_write_through(self):
        rows,pages=self.replay("staged",save(1,static=True)+"1\n"+kernel(False,[1],static=True),
                               static=True,through=True,pages=3)
        self.assertEqual(pages[0]["hbf_page"],PAGE)
        self.assertEqual(rows[0]["kv_clean_B"],0)
        self.assertEqual(rows[0]["hbm_write_B"],PAGE)
        self.assertEqual(rows[1]["replica_write_B"],2*PAGE)

    def test_reject_without_publication(self):
        self.replay("save",save(0),"capacity exhausted",pages=1)
        self.replay("save",save(0,0),"duplicate or out-of-range")
        self.replay("save","K 1 1\n1\n"+kernel(True,[0]),"coverage disagrees")
        self.replay("save","1\n"+kernel(True,[0]),"unfinished KV checkpoint")
