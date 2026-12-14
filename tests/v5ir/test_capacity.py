"""Capacity and prefix contracts, independent of timing fit."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

from v5ir.hardware import PAGE, RequestMemory, add_hardware_args, from_args, hardware
from v5ir.ir import Unsupported
from v5ir.session import Session
from v5ir.hisim import SingleRequest
from test_hisim import Batch, Device


class Budgets(unittest.TestCase):
    def test_config(self):
        base=hardware()
        self.assertEqual(hardware(base),base)
        self.assertEqual(base["hybrid"]["hbf_return"]["gbps"],1527.8)
        opts={"hybrid":{"lhb_capacity_B":PAGE,"replica_capacity_B":3*PAGE,
                        "rx_capacity_B":2*PAGE,"device_credits":17}}
        cfg=hardware(opts)
        self.assertNotIn("sram_capacity_B",opts["hybrid"])
        self.assertEqual(cfg["hybrid"]["sram_capacity_B"],3*PAGE)
        self.assertEqual(cfg["hybrid"]["replica_capacity_B"],3*PAGE)
        parser=argparse.ArgumentParser()
        add_hardware_args(parser)
        with self.assertRaises(Unsupported):
            from_args(parser.parse_args(["--capacity-mib","2","--lhb-mib","1"]))
        b=from_args(parser.parse_args(["--capacity-mib","16"]))["hybrid"]
        self.assertEqual(b["lhb_capacity_B"],b["replica_capacity_B"])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"repeat.json"
            path.write_text('{"gpu":{"sms":1,"sms":2}}')
            with self.assertRaises(Unsupported):
                from_args(parser.parse_args(["--hardware",str(path)]))

    def test_effective_hardware(self):
        from v5ir.runtime import memory_profile, GPU
        self.assertEqual(hardware(), memory_profile())
        self.assertEqual(GPU(**hardware()["gpu"]), GPU())
        cfg=hardware({"gpu":{"sms":66}, "service":{"entry_ns":350},
                      "hybrid":{"lhb_capacity_B":2*PAGE,"replica_capacity_B":5*PAGE}})
        for route,pool in (("staged",5),("direct",2)):
            s=Session(route,hardware=cfg)
            self.assertEqual((s.gpu.sms,s.service["entry_ns"],s.capacity),(66,350,pool*PAGE))

    def test_reject_invalid(self):
        for patch in [{"hbm":{"capacity_B":0}},{"hbm":{"groups":5}},{"l2":{"sum_slice_GBs":4200}},
                      {"hybrid":{"device_credits":False}},{"gpu":{"sms":0}},{"gpu":{"sms":{}}},
                      {"service":{"sfu_per_cycle":0}},{"hbm":{"queue_entries_per_direction":1}},
                      {"hybrid":{"bad_key":2}},{"hybrid":{"sram_capacity_B":PAGE}},
                      {"hybrid":{"replica_capacity_B":PAGE-1}},{"hybrid":{"rx":{"gbps":float('inf')}}}]:
            with self.subTest(obj=patch),self.assertRaises(Unsupported):
                hardware(patch)

    def session(self,**overrides):
        h=hardware({"hbm":{"capacity_B":6*PAGE},"hybrid":dict(
            {"lhb_capacity_B":PAGE,"replica_capacity_B":2*PAGE},**overrides)})
        s=Session("direct",hardware=h)
        for name,route in [("direct","direct"),("staged","staged"),("local","local")]:
            s.allocate(name,2048,source=True,external=True,route=route)
        for k in ("kv.k","kv.v"):
            s.allocate(k,1024)
        s.budget=RequestMemory(s,SimpleNamespace(tokens=1,limit=0,layers=1))
        return s

    def test_physical_budget(self):
        s=self.session()
        self.assertEqual(s.budget.fixed["workspace_limit_B"],PAGE)
        self.assertEqual(s.budget.limit,6*PAGE)
        for bad in [{"hbf_capacity_B":PAGE},{"lhb_capacity_B":0},{"rx_capacity_B":0},
                    {"replica_capacity_B":0},{"replica_capacity_B":4*PAGE}]:
            with self.subTest(bad=bad),self.assertRaises(Unsupported):
                self.session(**bad)

    def test_workspace_reuse(self):
        s=self.session()
        b=s.budget
        b.begin(s,0)
        buf=s.allocate("tmp",2048)
        with self.assertRaises(Unsupported):
            s.allocate("overflow",1)
        self.assertNotIn("overflow",s.objects)
        s.launches.append("pending")
        with self.assertRaises(Unsupported):
            b.finish(s)
        s.launches.clear()
        self.assertEqual(b.finish(s)["hbm_free_at_peak_B"],0)
        b.begin(s,1)
        other=s.allocate("other",16)
        self.assertEqual(other.base,buf.base)
        self.assertNotEqual(s.objects["tmp"][0],s.objects["other"][0])
        with self.assertRaises(Unsupported):
            s._view(buf,2)
        self.assertEqual(s.visible["other"],[])
        self.assertIn("kv.k",s.visible)
        b.finish(s)

    def test_layer_slots_preserve_id_lifetime_and_lane_isolation(self):
        s=self.session()
        b=s.budget
        b.begin(s,0)
        s.scope="a."
        old=s.allocate("L0.qkv",2048,scratch="qkv")
        s.scope="b."
        with self.assertRaisesRegex(Unsupported,"HBM workspace exhausted"):
            s.allocate("L0.qkv",2048,scratch="qkv")
        s.scope="a."
        new=s.allocate("L1.qkv",2048,scratch="qkv")
        self.assertEqual(old.base,new.base)
        self.assertNotEqual(old.allocation,new.allocation)
        with self.assertRaises(Unsupported):
            s._view(old,2)
        with self.assertRaises(Unsupported):
            s._read(new,new.base,new.base+2)
        report=b.finish(s)
        self.assertEqual(report["workspace_B"],PAGE)
        self.assertEqual(report["workspace_reused_B"],PAGE)
        self.assertFalse(b.scratch)

    def test_prefix_slots(self):
        def build():
            q=SingleRequest(dict(tokens=512,layers=1,decode_steps=1,prefix_ids=[17,18,19]),self.tmp)
            self.addCleanup(q.stack.close)
            return q
        with TemporaryDirectory() as tmp:
            self.tmp=tmp
            q=build()
            with self.assertRaises(ValueError):
                q.bind_prefix([2,1,3])
            q.bind_prefix([1,2,3])
            with self.assertRaises(ValueError):
                q.bind_prefix([1,2,3])
            dev=Device()
            forward=dev.forward
            def call(*args,**kwargs):
                rec=forward(*args,**kwargs)
                rec["context"]+=3
                return rec
            dev.forward=call
            q._open=lambda:q.stack.enter_context(dev)
            params=dict(phase="prefill",start_s=0,request_ids=["a"],kv_slots=list(range(4,516)),
                        request_slices=[("prefill",512,3)],token_ids=[[5]*512])
            for bad in ({"kv_slots":list(range(3,515))},{"request_slices":[("prefill",512,0)]}):
                reject=build()
                reject.bind_prefix([1,2,3])
                with self.assertRaises(ValueError):
                    reject.predict_step(Batch(512,3),**{**params,**bad})
            with self.assertRaises(ValueError):
                build().predict_step(Batch(512,3),**params)
            dt=q.predict_step(Batch(512,3),**params)
            q.predict_step(Batch(1,516),phase="decode",start_s=dt,request_ids=["a"],kv_slots=[516],
                           request_slices=[("decode",1,515)],token_ids=[[1]])
            self.assertEqual(dev.calls[0][1],list(range(512)))
            self.assertEqual(dev.calls[1][1],[512])
            q.retire(("a",))


if __name__=="__main__":
    unittest.main()
