"""Check the lifetime of a dirty sector independently of the launch that evicts it."""
import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_session import access, RES
from v5ir.session import Session, ReplayPolicy


@unittest.skipUnless(os.environ.get("V5_WORKER"), "requires v5 replay")
class WriteLedgerTest(unittest.TestCase):
    def test_write_merge_evict_and_reuse(self):
        # One virtual stride preserves partition, slice and set. No physical
        # allocation is needed. Sixteen intervening lines evict the first.
        stride = (1600 << 20) // 2
        s = Session()
        data = s.allocate("data", 16*stride+1)
        for k,indices in enumerate(([0], [1], [i*stride for i in range(1,17)], [2])):
            ev = [access(0,"STORE","X",data,indices)]
            s.events(f"store{k}",dict(X=(data,2)),RES,[ev],dict(origin="fixture"))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            s.export(d/"plan.txt")
            for flags in ([],["--audit-writes"]):
                subprocess.run([os.environ["V5_WORKER"],*flags],cwd=d,check=True,capture_output=True)
                summaries = [(d/f).read_bytes() for f in ("timeline.csv","summary.csv","events.csv")]
                if not flags:
                    self.assertFalse((d/"write_ledger.csv").exists())
                    before = summaries
                else:
                    self.assertEqual(before,summaries)
            with (d/"write_ledger.csv").open() as f:
                rows = {(int(v["pass"]),int(v["first_dirty_pass"])):v for v in csv.DictReader(f)}
            self.assertEqual(rows[1,0]["new_dirty_B"],"0")
            self.assertEqual(rows[1,0]["touched_B"],"32")
            self.assertEqual(rows[2,0]["writeback_B"],"32")
            self.assertEqual(rows[2,0]["dirty_payload_B"],"4")
            self.assertEqual(rows[3,3]["new_dirty_B"],"32")
            self.assertEqual(rows[3,3]["writeback_B"],"0")

    def test_dirty_workspace_can_be_reallocated(self):
        from types import SimpleNamespace
        from v5ir.hardware import RequestMemory
        # Two forwards touch different bytes in the same physical sector.
        # The first writer owns the dirty lifetime, the next writer owns its stores.
        s=Session()
        for key in ("kv.k","kv.v"):
            s.allocate(key,1024)
        s.budget=RequestMemory(s, SimpleNamespace(tokens=1, limit=0, layers=1))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            with (d/"plan.txt").open("x") as f:
                s.header(f,s.budget.limit,1,1,0)
            batches=[]
            for j in range(2):
                s.budget.begin(s,j)
                buf=s.allocate("temp"+str(j),16)
                ev=access(0,"STORE","X",buf,[j])
                s.events("store"+str(j),dict(X=(buf,2)),RES,[[ev]],{})
                batches.append("1\n"+s.launches.pop()[1])
                s.budget.finish(s)
            payload=("".join(batches)+"0\n").encode()
            for flags in ([],["--audit-writes"]):
                p=subprocess.run([os.environ["V5_WORKER"],"--stream",*flags],cwd=d,
                                 input=payload,capture_output=True)
                self.assertEqual(p.returncode,0,p.stderr.decode())
                stats=[(d/k).read_bytes() for k in ("timeline.csv","capacity.csv","summary.csv")]
                if flags:
                    self.assertEqual(before,stats)
                else:
                    before=stats
            with (d/"write_ledger.csv").open() as f:
                first,second=list(csv.DictReader(f))
            self.assertEqual((first["allocation"],second["allocation"]),("3","4"))
            self.assertEqual((first["new_dirty_B"],second["new_dirty_B"]),("32","0"))
            self.assertEqual((second["first_dirty_pass"],second["store_B"]),("0","2"))

    def test_reject_write_through(self):
        s = Session(policy=ReplayPolicy(store_policy="through"))
        b = s.allocate("x",1)
        s.events("write",dict(X=(b,2)),RES,[[access(0,"STORE","X",b,[0])]],{})
        with tempfile.TemporaryDirectory() as tmp:
            s.export(Path(tmp)/"plan.txt")
            p = subprocess.run([os.environ["V5_WORKER"],"--audit-writes"],cwd=tmp,capture_output=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn(b"requires sector writeback",p.stderr)

    def test_sm_backing_after_retirement(self):
        from v5ir.checker import Event
        from v5ir.ir import Unsupported
        from v5ir.runtime import GPU
        from v5ir.spill import SpillFrames, PREFILL, STACK, FRAME
        import numpy as np
        with self.assertRaises(Unsupported):
            Session(policy=ReplayPolicy(stack_layout="other"))
        for layout in ("cta","sm"):
            s=Session(gpu=GPU(sms=2),policy=ReplayPolicy(stack_layout=layout))
            res=dict(grid=[1,1,3],block=[256,1,1],registers=255,smem=65536)
            frames=SpillFrames(s,"fixture",res,PREFILL[0])
            frame=frames.buffer
            blocks=[]
            for i in range(3):
                def op(idx,kind,deps):
                    return Event(idx,kind,set(deps),(),0,tensor=STACK,buffer=frame,
                                 offsets=i*FRAME+np.arange(8),width=4)
                blocks.append([op(0,"STORE",[]),op(1,"LOAD",[0])])
            s.events("stack", {STACK:(frame,4)},res,blocks,dict(stack=frames.info),frames=frames)
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)/"case"
                s.run(os.environ["V5_WORKER"],d,logged=3)
                with (d/"events.csv").open() as f:
                    events=list(csv.DictReader(f))
                self.assertEqual(len(events),6)
                last={}
                for e in events:
                    z,sm=int(e["z"]),int(e["sm"])
                    addr=frame.base+(z if layout=="cta" else sm)*FRAME*4
                    self.assertEqual(int(e["first_address"]),addr)
                    self.assertLessEqual(last.get(sm,0),int(e['ready_fs']))
                    last[sm]=int(e['done_fs'])
                self.assertEqual(len(last),2)
                with (d/"summary.csv").open() as f:
                    summary=next(csv.DictReader(f))
                self.assertEqual(int(summary["l2_new_dirty_B"]),96 if layout=="cta" else 64)
                self.assertEqual(int(summary["write_B"]),96)
                if layout=="sm":
                    plan=d/"plan.txt"
                    text=plan.read_text()
                    self.assertIn("variable_sm_stack 1 ",text)
                    plan.write_text(text.replace("variable_sm_stack 1 ","variable_sm_stack 2 "))
                    p=subprocess.run([os.environ["V5_WORKER"]],cwd=d,capture_output=True)
                    self.assertNotEqual(p.returncode,0)
                    self.assertIn(b"single resident",p.stderr)
