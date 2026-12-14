"""Dynamic dispatch boundaries and event-driven cross-kernel progress."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import test_concurrency as tc
from test_session import RES, access, transfer
from v5ir.checker import Event
from v5ir.concurrency import Work
from v5ir.dependencies import schedule
from v5ir.fused import BatchLayout
from v5ir.ir import Unsupported
from v5ir.import_batch import bundle_for_width, check_bundle, validate_workload
from v5ir.workload import prompt_rows


class ChunkProgress(unittest.TestCase):
    def make(self, step, n, live, slots):
        model=SimpleNamespace(tokens=n,next_step=step,limit=7,session=self,failed=False,
                              prefix=2,chunk_size=16,live_slots=live,occupied=set(live),kv_capacity=256)
        return Work(str(slots[0]),0,model,[2]*len(slots),slots)

    def test_intermediate_and_final(self):
        a=self.make(0,5,[],[5,7,8])
        b=BatchLayout.bind([a])
        self.assertEqual((b.queries,b.contexts,b.indices),([3],[5],[0,1]))
        b.publish([a])
        self.assertEqual(a.model.next_step,0)
        a.slots=[9,3]
        a.ids=[1,1]
        b=BatchLayout.bind([a])
        self.assertEqual((b.queries,b.contexts,b.indices),([2],[7],[0,1,7,9,10]))
        self.assertEqual(b.positions,[5,6])
        b.publish([a])
        self.assertEqual(a.model.next_step,1)
        self.assertEqual(a.model.live_slots,[5,7,8,9,3])

    def test_resumed_chunk_and_two_decodes(self):
        a=self.make(0,10,[0,1],[7,8])
        b=self.make(2,1,[2,4],[9])
        c=self.make(1,2,[3,5],[10])
        jobs=[a,b,c]
        x=BatchLayout.bind(jobs,allow_mixed=True)
        self.assertEqual(x.qptr,[0,2,3,4])
        self.assertEqual(x.kvptr,[0,4,8,12])
        self.assertEqual(x.indices,[0,1,2,3,0,1,4,6,0,1,5,7])
        self.assertEqual(x.contexts,[6,5,5])
        x.publish(jobs)
        self.assertEqual([j.model.next_step for j in jobs],[0,3,2])

    def test_reject_overlap_and_overshoot(self):
        for slots in [[8,1],[8,9,10]]:
            with self.assertRaises(Unsupported):
                BatchLayout.bind([self.make(0,3,[1],slots)])

    @unittest.skipUnless(os.getenv("V5_DYNAMIC"),"requires B=2..4 traces")
    def test_exact_width_selection(self):
        root=Path(os.environ["V5_DYNAMIC"])
        specs=[dict(tokens=n,arrival_ms=0) for n in (4095,3,5,7)]
        self.assertTrue(validate_workload(root,specs,4,adaptive=True,chunk_size=2048))
        for b in (2,3,4):
            self.assertEqual(check_bundle(bundle_for_width(root,b))[0],b)
        with self.assertRaises(Unsupported):
            validate_workload(root,specs,4,adaptive=True)
        with self.assertRaises(Unsupported):
            validate_workload(root,specs,4,adaptive=True,chunk_size=2049)
        with self.assertRaises(Unsupported):
            bundle_for_width(root,5)

    @unittest.skipUnless(os.getenv("V5_A100"),"requires prompt archive")
    def test_synthetic_long_prompt(self):
        rows=prompt_rows(Path(os.environ["V5_A100"]),2049)
        self.assertEqual(len(rows),2049)
        self.assertEqual(rows[0],rows[-1])


@unittest.skipUnless(os.getenv("V5_WORKER"),"requires v5 worker")
class ScheduledKernels(unittest.TestCase):
    fixture=tc.ParallelWorker.fixture
    replay=tc.ParallelWorker.replay

    def op(self,s,x,name,kind,work,**kwargs):
        s.events(name,{"X":(x,2)},RES,[[Event(0,kind,set(),(),0,work=work)]],{})
        s.launches[-1][0].update(**kwargs)

    def test_slow_lane_does_not_hold_fast_chain(self):
        s,x=self.fixture()
        self.op(s,x,"fast","ELEMENTWISE",64)
        self.op(s,x,"next","ELEMENTWISE",64)
        self.op(s,x,"slow","MATMUL",20480000)
        schedule([s.launches[:2],s.launches[2:]])
        (a,b,c),r=self.replay(s,[[0,1,2]])
        self.assertEqual(len(r),1)
        self.assertEqual(a['finish_fs'],b['start_fs'])
        self.assertLess(b['finish_fs'],c['finish_fs'])
        self.assertEqual(a['group_drained_fs'],c['finish_fs'])

    def test_explicit_event_and_delayed_submit(self):
        s,x=self.fixture()
        self.op(s,x,"first","ELEMENTWISE",64,stream="a")
        self.op(s,x,"signal","MATMUL",2048000,stream="b",submit_offset_fs=12345)
        self.op(s,x,"join","ELEMENTWISE",64,stream="a",wait_for=[1])
        schedule([s.launches])
        (a,b,c),_=self.replay(s,[[0,1,2]],at=17)
        self.assertEqual(b['start_fs'],12362)
        self.assertEqual(c['start_fs'],max(a['finish_fs'],b['finish_fs']))

    def test_stream_plan_is_scoped_by_layer_and_lane(self):
        from v5ir.dependencies import assign_streams, validate_streams
        plan=validate_streams({"prefill":{"kv_pack_v":{"stream":"custom","after":["rope"]}}})
        def item(role,layer):
            return (dict(views={},store_views=[],role=role,layer=layer,phase="prefill"),"")
        def layer(n):
            return [item(r,n) for r in ("rope","kv_store","kv_pack_k","kv_pack_v")]
        lanes=[layer(0)+layer(1),layer(0)]
        assign_streams(lanes,plan)
        ops=[m for m,_ in schedule(lanes)]
        self.assertEqual([ops[i]["depends_on"] for i in (3,7,11)],[[0],[3,4],[8]])
        self.assertEqual(ops[3]["execution_stream"],"0/custom")
        with self.assertRaises(Unsupported):
            assign_streams([[item("kv_pack_v",0)]],plan)
        with self.assertRaises(Unsupported):
            assign_streams([[item("unrelated",0)]],plan)
        with self.assertRaises(Unsupported):
            validate_streams({"prefill":{"rope":{"stream":"a","after":["rope"]}}})

    def test_incomplete_dag_rejected(self):
        s,x=self.fixture()
        self.op(s,x,"cyclic","ELEMENTWISE",64,wait_for=[0])
        with self.assertRaises(Unsupported):
            schedule([s.launches])

    def test_write_dependencies_and_independent_worker_check(self):
        s,x=self.fixture()
        y=s.allocate("y",16)
        z=s.allocate("z",16)
        transfer(s,"write",x,y,[0],[0])
        transfer(s,"read",y,z,[0],[0])
        s.events("overwrite",{"X":(y,2),"Y":(y,2)},RES,
                 [[access(0,"LOAD","X",y,[0]),access(1,"STORE","Y",y,[0],[0])]],{},inplace=("X",))
        schedule([[item] for item in s.launches])
        self.assertEqual([m['depends_on'] for m,_ in s.launches],[[],[0],[0,1]])
        (a,b,c),_=self.replay(s,[[0,1,2]])
        self.assertEqual(b['start_fs'],a['finish_fs'])
        self.assertEqual(c['start_fs'],b['finish_fs'])
        s.launches[1][0]['depends_on']=[]
        self.replay(s,[[0,1,2]],fail="overlapping writable views")

    def test_consumer_waits_for_direct_read(self):
        s,x=self.fixture("direct")
        for j in range(2):
            s.events("load"+str(j),{"X":(x,2)},RES,[[access(0,"LOAD","X",x,[0])]],{})
        self.op(s,x,"consumer","ELEMENTWISE",64,wait_for=[0,1])
        schedule([[item] for item in s.launches])
        (a,b,c),r=self.replay(s,[[0,1,2]])
        self.assertEqual(c['start_fs'],max(a['finish_fs'],b['finish_fs']))
        self.assertEqual(r[0]['hbf_submitted'],1)
        self.assertEqual(r[0]['read_B'],4)
