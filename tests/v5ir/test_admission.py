"""Scheduler admission, virtual slots, physical reservations and resource release."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from v5ir.admission import Admission, contiguous_pages, estimate, plan
from v5ir.hardware import PAGE, hardware
from v5ir.ir import Unsupported
from test_kv_lifecycle import step,release
from test_kv_writeback import header


class PhysicalAdmission(unittest.TestCase):
    def test_chunk_boundaries_count_physical_pages(self):
        for n in range(1,70):
            for chunk in (0,1,2,3,5,8,13,16,31,64,128):
                size=chunk or n
                pages=[len({i//2 for i in range(start,min(n,start+size))})
                       for start in range(0,n,size)]
                self.assertEqual(contiguous_pages(n,chunk),(sum(pages),max(pages)))

    def test_same_footprint_for_contiguous_single_request(self):
        for background in (False,True):
            for chunk in (0,128):
                hw=hardware(dict(hybrid=dict(kv_writeback="direct",kv_async=background,
                                               hbf_capacity_B=3<<20)))
                jobs=[dict(id="a",tokens=512,decode_steps=2)]
                s=dict(layers=1,max_running=1,requests=jobs,chunk_size=chunk,
                       kv_capacity=514,hardware=hw)
                p=plan(s,0,0,0,3<<20,None)
                self.assertTrue(p["compact"])
                self.assertEqual(estimate(p,jobs,{},0)["hbf_need_B"],516*PAGE)
                with self.assertRaises(Unsupported):
                    plan(s,0,0,0,515*PAGE,None)

    def test_ordered_append_does_not_reclaim_old_hbf_pages(self):
        q=self.make(mode="direct",cap=16*PAGE,decode=2)
        self.assertTrue(q.allow("a",[],{},0,0))
        self.assertFalse(q.allow("b",["a"],{},0,0))
        self.assertTrue(q.allow("b",[],{},8*PAGE,9))
        self.assertEqual(q.deferred["HBF"],1)

    def test_fixed_prefill_packs_across_request_boundary(self):
        hw=hardware(dict(hybrid=dict(kv_writeback="direct",hbf_capacity_B=6*PAGE)))
        jobs=[dict(id=k,tokens=3,decode_steps=0) for k in ("a","b")]
        s=dict(layers=1,max_running=2,requests=jobs,kv_capacity=6,hardware=hw,batch_ir="pair")
        p=plan(s,0,0,0,6*PAGE,None)
        self.assertFalse(p["ordered_append"])
        self.assertEqual(estimate(p,jobs,{},0)["hbf_need_B"],6*PAGE)
        with self.assertRaisesRegex(Unsupported,"capacity-limited batch"):
            plan(s,0,0,0,5*PAGE,None)

    def make(self, n=6, offload=False, cap=None, mode="off", chunk=16, tokens=3, decode=5):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)
        self.spec=[dict(id=k,tokens=tokens,decode_steps=decode) for k in ("a","b")]
        self.unit=2*PAGE
        self.fixed=8<<20
        self.hbm=self.fixed+(8<<20)+n*self.unit
        hw=hardware(dict(hbm=dict(capacity_B=self.hbm),hybrid=dict(kv_offload=offload,
                    kv_writeback=mode,hbf_capacity_B=cap)))
        s=dict(layers=1,requests=self.spec,max_running=2,hardware=hw,chunk_size=chunk,
               adaptive=True,kv_capacity=2048)
        self.settings=s
        s["admission"]=plan(s,self.fixed,0,0,cap,8)
        self.q=Admission(s,self.out)
        return self.q

    def test_wait_then_reuse(self):
        q=self.make()
        self.assertEqual(q.plan["device_slots"],12)
        self.assertTrue(q.allow("a",[],{},0,0))
        self.assertFalse(q.allow("b",["a"],{},0,0))
        self.assertFalse(q.allow("b",[],{"a":[1,2,3]},0,5))
        self.assertTrue(q.allow("b",[],{},0,12))
        self.assertEqual(q.deferred,dict(HBM=2,HBF=0))
        self.assertEqual([json.loads(x)["event"] for x in q.path.read_text().splitlines()],
                         ["eligible","defer","defer","eligible"])

    def test_same_capacity_different_place(self):
        q=self.make(offload=True,mode="direct")
        self.assertTrue(q.allow("b",["a"],{},0,0))
        self.assertTrue(q.allow("b",[],{"a":[1,2,3,4]},4*self.unit,8))
        self.assertEqual(q.plan["hbm_kv_B"],6*self.unit)
        self.assertEqual(q.plan["logical_slots"],q.plan["device_slots"])

    def test_hbf_remaining_and_release(self):
        q=self.make(offload=True,mode="staged",cap=8*PAGE,decode=2)
        self.assertTrue(q.allow("a",[],{},0,0))
        self.assertFalse(q.allow("b",["a"],{},0,0))
        self.assertFalse(q.allow("b",[],{"a":[1,2,3]},4*PAGE,8))
        self.assertTrue(q.allow("b",[],{},0,10))
        self.assertEqual(q.deferred["HBF"],2)

    def test_oversized_and_legacy(self):
        with self.assertRaisesRegex(Unsupported,"alone exceeds HBM"):
            self.make(n=3)
        with self.assertRaisesRegex(Unsupported,"alone exceeds HBF"):
            self.make(offload=True,mode="direct",cap=6*PAGE,decode=2)
        with self.assertRaisesRegex(Unsupported,"append-only HBF"):
            self.make(mode="save",cap=8*PAGE,decode=2)
        self.make()
        with self.assertRaisesRegex(Unsupported,"static HBF"):
            plan(self.settings,self.fixed,0,2*PAGE,PAGE,8)
        with self.assertRaisesRegex(Unsupported,"one KV"):
            plan(self.settings,self.fixed,6*self.unit,0,None,8)

    def test_device_rows_released_in_arbitrary_order(self):
        q=self.make()
        rows=q.bind([999,4,67])
        self.assertEqual(rows,[0,1,2])
        with self.assertRaises(Unsupported):
            q.bind([4])
        with self.assertRaises(Unsupported):
            q.release([999],[2])
        q.release([4],[1])
        self.assertEqual(q.bind([500,678]),[1,3])
        self.assertEqual(q.bound[67],2)
        self.assertEqual(q.peak,4)
        with self.assertRaises(Unsupported):
            q.bind(list(range(100,109)))
        self.assertEqual(len(q.bound),4)

    def test_chunked_decode_reservation(self):
        q=self.make(n=4,mode="direct",offload=True,tokens=101,decode=32,chunk=4)
        need=estimate(q.plan,self.spec,{"a":list(range(103))},10*self.unit)
        self.assertEqual(need["hbm_need_B"],4*self.unit)
        self.assertEqual(need["hbf_need_B"],(10+30+133)*self.unit)
        self.assertFalse(need["blocked"])

    def test_immutable_batch_and_max_requests(self):
        self.make()
        self.settings.update(batch_ir='archived',adaptive=False)
        with self.assertRaisesRegex(Unsupported,"adaptive-ir"):
            plan(self.settings,self.fixed,0,0,None,8)

    def test_reference_and_optimized_share_contract(self):
        if not os.getenv("V5_WORKER"):
            self.skipTest("requires v5 worker")
        for mode in ("direct","staged"):
            packets=[]
            for flags in [[],["--no-idle-sdk-fastpath"]]:
                with TemporaryDirectory() as tmp:
                    d=Path(tmp)
                    (d/"plan.txt").write_text(header(mode,kv_async=True,kv_offload=True,pages=4,tx=1))
                    cycle=step([0])+step([1],[0])+release(0,1)
                    subprocess.run([os.environ["V5_WORKER"],"--stream",*flags],input=cycle*2+"0\n",
                                   text=True,cwd=d,capture_output=True,check=True,timeout=30)
                    packets.append({f.name:f.read_bytes() for f in d.glob("*.csv")})
            self.assertIn("kv_pages.csv",packets[0])
            self.assertEqual(packets[0],packets[1])
