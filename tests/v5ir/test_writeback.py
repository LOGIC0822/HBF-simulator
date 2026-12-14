"""Regression checks for the common replay policy, dirty traffic and loop fences."""
import csv
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cases import attention
from test_session import RES, access, transfer
from v5ir.checker import Event
from v5ir.ir import Unsupported
from v5ir.runtime import GPU
from v5ir.session import ReplayPolicy, Session


class Dependencies(unittest.TestCase):
    def test_invalid_policy(self):
        for args in (dict(store_policy="flush"),dict(dot_rate=2049),dict(panel_cycles=-1)):
            with self.assertRaises(Unsupported):
                Session(policy=ReplayPolicy(**args))

    def test_inplace_requires_ownership_and_read_before_write(self):
        s=Session()
        a=s.allocate("a",32,external=True)
        x=s.allocate("x",32)
        transfer(s,"init",a,x,np.arange(32),np.arange(32))
        def update(name,src,dst,ordered=True,ctas=1):
            ev=[access(0,"LOAD","X",x,src),access(1,"STORE","Y",x,dst,[0] if ordered else [])]
            s.events(name,dict(X=(x,2),Y=(x,2)),dict(RES,grid=[ctas,1,1]),
                     [ev]*ctas,dict(origin="test"),inplace=("X",))
        with self.assertRaisesRegex(Unsupported,"unordered"):
            update("race",[1],[1],False)
        with self.assertRaisesRegex(Unsupported,"range mismatch"):
            update("wrong",[1],[2])
        with self.assertRaisesRegex(Unsupported,"overlapping producers"):
            update("duplicate",[1],[1],ctas=2)
        update("valid",[1],[1])
        self.assertEqual(s.visible["x"],[(x.base,x.base+64)])

    @unittest.skipUnless(os.getenv("V5_A100"),"requires captured stage2")
    def test_conditional_split_reuse(self):
        b=attention(Path(os.environ["V5_A100"])/"t512","_fwd_kernel_stage2",513)
        graph=b.expand((0,0,0))
        rounds=sorted(set(e.iteration for e in graph if e.tensor=="Mid_O"))
        self.assertGreater(len(rounds),1)
        for a,z in zip(rounds,rounds[1:]):
            prev={e.id for e in graph if e.iteration==a}
            next_loads=[e for e in graph if e.iteration==z and e.kind=="LOAD"]
            self.assertEqual({e.tensor for e in next_loads},{"Mid_O","Mid_O_1"})
            self.assertTrue(all(prev<=e.deps for e in next_loads))


@unittest.skipUnless(os.getenv("V5_WORKER"),"requires v5 worker")
class Replay(unittest.TestCase):
    def run_plan(self,s):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"run"
            rows=s.run(os.environ["V5_WORKER"],d,logged=2)
            with (d/"events.csv").open() as f:
                return rows,list(csv.DictReader(f))

    def test_dirty_overwrite_and_no_forced_flush(self):
        for policy in ("through","writeback"):
            s=Session(policy=ReplayPolicy(store_policy=policy))
            x=s.allocate("X",16)
            s.events("init",dict(X=(x,2)),RES,[[access(0,"STORE","X",x,[0])]],{})
            s.events("update",dict(X=(x,2)),RES,[
                [access(0,"LOAD","X",x,[0]),access(1,"STORE","X",x,[0],[0])]],{},inplace=("X",))
            rows,ev=self.run_plan(s)
            wb=policy=="writeback"
            self.assertEqual([x["write_B"] for x in rows],[2,2])
            self.assertEqual([x["l2_new_dirty_B"] for x in rows],[32 if wb else 0,0])
            self.assertEqual([x["hbm_write_B"] for x in rows],[0,0] if wb else [2,2])
            self.assertEqual(rows[-1]["l2_dirty_B"],32 if wb else 0)
            self.assertEqual(rows[-1]["hit_B"],2)
            self.assertGreater(int(ev[0]["done_fs"]),int(ev[0]["ready_fs"]))

    def test_one_partial_victim_per_conflict(self):
        # Construct 17 lines of one 16-way set in the current XOR geometry.
        offsets=[]
        stripe=0
        while len(offsets)<17:
            pair=40*stripe+(-(stripe//128))%40
            if (stripe ^ (stripe>>7))%128==0:
                line=2*pair
                addr=((line&63)|((line&~63)<<1))*128
                if (addr & 0x122000).bit_count()%2:
                    addr|=8192
                offsets.append(addr//2)
            stripe+=1
        s=Session()
        x=s.allocate("X",max(offsets)+1)
        for i,off in enumerate(offsets):
            s.events("store"+str(i),dict(X=(x,2)),RES,[[access(0,"STORE","X",x,[off])]],{})
        rows,_=self.run_plan(s)
        self.assertEqual([v["hbm_write_B"] for v in rows],[0]*16+[32])
        self.assertEqual(rows[-1]["l2_dirty_B"],16*32)
        self.assertEqual(sum(r["hbm_read_B"] for r in rows),0)

    def test_dependent_dots_do_not_serialize_independent_ctas(self):
        s=Session(gpu=GPU(sms=1),policy=ReplayPolicy(dot_rate=0,panel_cycles=500))
        a=s.allocate("A",64,external=True)
        ops=[Event(0,"MATMUL",set(),(),0,work=65536,local_read=4096,k_fragments=2),
             Event(1,"ELEMENTWISE",{0},(),0,work=64)]
        s.events("dot",dict(A=(a,2)),dict(RES,grid=[2,1,1]),[ops,ops],{})
        _,events=self.run_plan(s)
        dots=[e for e in events if e["kind"]=="MATMUL"]
        for e in dots:
            self.assertGreaterEqual(int(e["done_fs"])-int(e["enqueue_or_service_fs"]),
                                    1000*10**15//s.gpu.clock_hz)
            user=next(i for i in events if i["kind"]=="ELEMENTWISE" and i["z"]==e["z"])
            self.assertEqual(e["done_fs"],user["ready_fs"])
        self.assertLess(int(dots[1]["enqueue_or_service_fs"]),int(dots[0]["done_fs"]))

