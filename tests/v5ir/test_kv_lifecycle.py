"""Managed KV pages, real SystemC ACKs and the v5 GPU/Hybrid event timeline."""
import csv
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from v5ir.hardware import PAGE, RequestMemory, hardware
from v5ir.ir import Unsupported
from v5ir.session import Session
from test_kv_writeback import header, kernel


def step(slots, history=(), *, static=False, extra=""):
    fields=" ".join(map(str,[len(slots),*slots]))
    parts=[kernel(True,slots,static=static)]
    if history:
        parts.append(kernel(False,[*history,*slots],static=static))
    if extra:
        parts.append(extra)
    return f"B {fields}\nK {fields}\n{len(parts)}\n"+"".join(parts)


def release(*slots):
    return "R "+" ".join(map(str,[len(slots),*slots]))+"\n"


class OnlineCapacity(unittest.TestCase):
    def make(self,offload):
        cfg=hardware({"hbm":{"capacity_B":3*PAGE},"hybrid":{"kv_writeback":"direct","kv_offload":offload}})
        s=Session(hardware=cfg)
        kv=[s.allocate(name,8192) for name in ("kv.k","kv.v")]
        model=SimpleNamespace(tokens=8,limit=0,layers=1,persistent=[({},kv)])
        s.budget=RequestMemory(s,model)
        return s

    def test_hbm_sized_for_touched_pages(self):
        with self.assertRaises(Unsupported):
            self.make(False)
        s=self.make(True)
        b=s.budget
        self.assertEqual(b.fixed["online_kv_virtual_B"],8*PAGE)
        self.assertEqual(b.fixed["online_kv_reserved_B"],0)
        for i,slots in enumerate(([0,1],[2],[5],[7])):
            b.begin(s,i,slots)
            s.allocate("work"+str(i),2048)
            with self.assertRaises(Unsupported):
                s.allocate("extra",2048)
            values=b.finish(s)
            self.assertEqual(values["hbm_peak_B"],3*PAGE)
            self.assertEqual(values["kv_hbm_committed_B"],2*PAGE)
        with self.assertRaises(Unsupported):
            b.begin(s,5,[0,2])

    def test_reject_missing_history_and_bad_flags(self):
        for kw in [dict(kv_async=True),dict(kv_writeback="save",kv_offload=True),
                   dict(kv_writeback="direct",kv_async=1),dict(kv_writeback="direct",kv_offload="on")]:
            with self.subTest(kw=kw),self.assertRaises(Unsupported):
                hardware({"hybrid":kw})


@unittest.skipUnless(os.getenv("V5_WORKER"),"requires a worker built with the partner SDK")
class Lifecycle(unittest.TestCase):
    def run_stream(self,body,mode="direct",*,pages=16,async_io=True,offload=True,static=False,
                   tx=1,credits=1,error=None,audit=False):
        config=header(mode,pages=pages,kv_async=async_io,kv_offload=offload,static=static,tx=tx)
        lines=config.splitlines()
        fields=lines[10].split()
        fields[0]=str(credits)
        lines[10]=" ".join(fields)
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            (out/"plan.txt").write_text("\n".join(lines)+"\n")
            cmd=[os.environ["V5_WORKER"],"--stream"]
            if audit:
                cmd.append("--audit-writes")
            p=subprocess.run(cmd,cwd=tmp,text=True,input=body+"0\n",capture_output=True,timeout=20)
            if error:
                self.assertNotEqual(p.returncode,0)
                self.assertIn(error,p.stderr)
                return
            self.assertEqual(p.returncode,0,p.stderr)
            def load(filename):
                with (out/filename).open() as f:
                    return [{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)]
            return load("summary.csv"),load("kv_pages.csv"),load("kv_release.csv")

    def test_shared_half_page_liveness(self):
        body=step([0,1])+release(0)+step([2],[1])+release(1,2)
        for route in ["direct","staged"]:
            rows,pages,released=self.run_stream(body,route,pages=4)
            self.assertEqual([r["remaining_mask"] for r in released],[2,2,0,0,0,0])
            self.assertEqual(rows[-1]["kv_remote_load_B"],PAGE)
            self.assertEqual(rows[-1]["hbf_read_B"],2*PAGE)
            self.assertEqual(len(pages),4)
        self.run_stream(body,pages=2,error="capacity exhausted")

    def test_reuse_after_read_requires_fresh_fetch(self):
        cycle=step([0])+step([1],[0])+release(0,1)
        for route in ["direct","staged"]:
            rows,pages,released=self.run_stream(cycle*3,route,pages=4)
            self.assertEqual([p["hbf_page"] for p in pages],list(range(0,4*PAGE,PAGE))*3)
            self.assertEqual(rows[-1]["hbf_peak_B"],4*PAGE)
            self.assertEqual(rows[-1]["kv_reused_pages"],8)
            self.assertEqual(sum(x["hbf_read_B"] for x in rows),6*PAGE)
            self.assertEqual(sum(x["kv_hbm_released_B"] for x in rows),12*PAGE)
            self.assertTrue(all(p["ack_fs"]<=p["published_fs"] for p in pages))
            self.assertEqual(len(released),12)

    def test_background_overlap_and_source_order(self):
        body=step([0,2])+step([1],[0,2])+release(0,1,2)
        sync,_,_=self.run_stream(body,async_io=False)
        rows,pages,_=self.run_stream(body,audit=True)
        for col in ("write_B","read_B","hbf_write_B","hbf_read_B","kv_valid_B","kv_hbm_released_B"):
            self.assertEqual(sum(x[col] for x in sync),sum(x[col] for x in rows))
        self.assertGreater(sum(x["kv_source_waits"] for x in rows),0)
        self.assertGreater(sum(x["kv_overlap_fs"] for x in rows),0)
        self.assertEqual(sum(x["kv_overlap_fs"] for x in sync),0)
        for r in rows:
            self.assertEqual(r["kv_overlap_fs"]+r["kv_tail_fs"],r["kv_save_fs"])
            self.assertLessEqual(r["peak_sdk_transactions"],1)
        for a,b in zip(pages,pages[1:]):
            self.assertLessEqual(a["ack_fs"],b["begin_fs"])

    def test_simultaneous_sdk_read_write(self):
        read="remote variable 1 1\nW 0 4096 1 0\n1 1 1\n0 0 0\n0 LOAD W 0 0 0 1\n0 128 1 0\n"
        body=step([0,2],static=True,extra=read)+release(0,2)
        one,_,_=self.run_stream(body,static=True,credits=1)
        two,pages,_=self.run_stream(body,static=True,credits=2)
        self.assertTrue(all(p["hbf_page"]>=PAGE for p in pages))
        self.assertEqual(sum(x["sdk_mixed_admissions"] for x in one),0)
        self.assertGreater(sum(x["sdk_mixed_admissions"] for x in two),0)
        self.assertEqual(two[-1]["peak_sdk_transactions"],2)
        for rows in (one,two):
            self.assertEqual(sum(x["hbf_write_B"] for x in rows),4*PAGE)
            self.assertEqual(sum(x["hbf_read_B"] for x in rows),PAGE)

    def test_save_keeps_hbm_and_reclaims_hbf(self):
        cycle=step([0])+step([1],[0])+release(0,1)
        rows,_,_=self.run_stream(cycle*2,"save",pages=4,offload=False)
        self.assertEqual(sum(x["kv_hbm_released_B"]+x["hbf_read_B"] for x in rows),0)
        self.assertEqual(rows[-1]["kv_reused_pages"],4)

    def test_no_early_publish_or_stale_retirement(self):
        self.run_stream(step([0])+step([0]),error="cannot overwrite a live")
        self.run_stream(step([0])+release(0)+release(0),error="unknown retired")
        self.run_stream(step([0])+release(0)+step([1],[0]),error="outside live slots")
        self.run_stream("B 1 1\nK 1 0\n",error="differs from admission")
        self.run_stream("B 1 0\n1\n"+kernel(True,[0])+release(0),error="premature KV retirement")
        self.run_stream(step([0]),error="unfinished KV checkpoint")
