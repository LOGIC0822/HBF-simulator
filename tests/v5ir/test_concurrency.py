"""Deterministic kernel resource checks, plus request and scheduler boundaries."""
import csv
from pathlib import Path
import os
import json
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from test_session import RES, access, transfer
from v5ir.batch_requests import BatchRequests
from v5ir.checker import Event
from v5ir.concurrency import groups, packet
from v5ir.hardware import RequestMemory, hardware
from v5ir.ir import Unsupported
from v5ir.session import Session
from v5ir.workload import workload


class Grammar(unittest.TestCase):
    def test_fifo_and_forks(self):
        def item(role):
            return dict(role=role,kind="KERNEL",layer=1),None
        a=[item(k) for k in ("kv_store","kv_pack_k","kv_pack_v","prefill_attention")]
        b=[item(k) for k in ("norm1","qkv")]
        for mode,counts in [("intra",[1,2,1,1,1]),("serial",[1]*6),
                            ("inter",[1,1,2,1,1]),("both",[1,1,3,1])]:
            seq=list(groups([a,b],mode))
            self.assertEqual([len(t) for t in seq],counts)
        with self.assertRaises(Unsupported):
            list(groups([a[1:2]],"both"))

    def test_reject_bad_workload(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"requests.json"
            a=SimpleNamespace(requests_json=f, recorded_outputs=False,prompt_json=None,
                              tokens=512,decode_steps=2,max_running_requests=2)
            x=dict(id="a",input_ids=[1]*512)
            for value in ([],[x,x],[dict(x,arrival_ms=-1)],[dict(x,arrival_ms=2**64//10**12+1)],
                          [dict(x,tokens=64)],[dict(x,decode_steps=-1)]):
                f.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    workload(a,None,[])


@unittest.skipUnless(os.environ.get("V5_WORKER"), "requires v5 replay")
class ParallelWorker(unittest.TestCase):
    def fixture(self, route="local"):
        s=Session(route,hardware=hardware({"gpu":{"sms":1}}))
        x=s.allocate("shared",2048,source=True,external=True)
        for name in ("kv.k","kv.v"):
            s.allocate(name,1024)
        s.budget=RequestMemory(s,SimpleNamespace(tokens=1,limit=0,layers=1))
        s.budget.begin(s,0)
        return s,x

    def replay(self,s,sets,*,fail=None,at=0):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with (root/"plan.txt").open("w") as out:
                s.header(out,s.budget.limit,1,1,0)
            for m,_ in s.launches:
                m["kind"]="KERNEL"
            data=f"{len(sets)} {at}\n"+"".join(packet([s.launches[i] for i in g],s.gpu) for g in sets)+"0\n"
            child=subprocess.run([os.environ["V5_WORKER"],"--stream","--parallel"],cwd=root,
                                 input=data,text=True,capture_output=True,timeout=30)
            if fail:
                self.assertNotEqual(child.returncode,0)
                self.assertIn(fail,child.stderr)
                return
            self.assertEqual(child.returncode,0,child.stderr)
            def load(name):
                with (root/(name+".csv")).open() as f:
                    return [{k:int(v) if k!="kernel" else v for k,v in r.items()} for r in csv.DictReader(f)]
            return load("kernels"),load("summary")

    def compute(self,second="ELEMENTWISE",smem=0,n=1):
        s,x=self.fixture()
        for j,(kind,work) in enumerate([("ELEMENTWISE",64000),(second,2048000 if second=="MATMUL" else 64000)]):
            res=dict(RES,grid=[n,1,1],smem=smem)
            s.events("op"+str(j),{"X":(x,2)},res,[[Event(0,kind,set(),(),0,work=work)] for _ in range(n)],{})
        return self.replay(s,[[0,1]],at=100000)

    def test_same_port_serial_service(self):
        (a,b),rows=self.compute()
        self.assertEqual(a["start_fs"],100000)
        self.assertEqual(a["first_cta_fs"],b["first_cta_fs"])
        self.assertEqual(a["peak_kernels_sm"],2)
        self.assertGreater(b["finish_fs"],a["finish_fs"])
        self.assertLessEqual(abs((b["finish_fs"]-a["finish_fs"])-(a["finish_fs"]-a["first_cta_fs"])),1)
        self.assertEqual(rows[0]["events"],2)

    def test_independent_ports(self):
        (a,b),_=self.compute("MATMUL")
        self.assertEqual(a["finish_fs"],b["finish_fs"])

    def test_occupancy_and_refill(self):
        (a,b),_=self.compute(smem=100*1024,n=3)
        self.assertEqual(a["peak_blocks_sm"],1)
        self.assertEqual(a["peak_kernels_sm"],1)
        self.assertLess(a["first_cta_fs"],b["first_cta_fs"])
        self.assertLess(b["first_cta_fs"],a["finish_fs"])
        self.assertLess(a["finish_fs"],b["finish_fs"])

    def test_write_alias_requires_fence(self):
        s,x=self.fixture()
        y=s.allocate("y",16)
        z=s.allocate("z",16)
        transfer(s,"first",x,y,[0],[0])
        transfer(s,"second",y,z,[0],[0])
        self.replay(s,[[0,1]],fail="overlapping writable views")
        (a,b),_=self.replay(s,[[0],[1]])
        self.assertEqual(a["group_drained_fs"],b["start_fs"])

    def test_duplicate_store(self):
        s,x=self.fixture()
        y=s.allocate("y",16)
        transfer(s,"write",x,y,[0],[0])
        self.replay(s,[[0,0]],fail="overlapping writable views")

    def test_kv_rows_share_view_and_page_but_not_dependencies(self):
        from v5ir.dependencies import schedule
        s=Session(hardware=hardware({"gpu":{"sms":1}}))
        x=s.allocate("input",2048,external=True)
        k=s.allocate("kv.k",2048)
        s.allocate("kv.v",2048)
        s.budget=RequestMemory(s,SimpleNamespace(tokens=2,limit=0,layers=1))
        s.budget.begin(s,0)
        transfer(s,"store_a",x,k,range(1024),range(1024))
        transfer(s,"store_b",x,k,range(1024),range(1024,2048))
        for i in (0,1):
            s.events("read"+str(i),{"K":(k,2)},RES,
                     [[access(0,"LOAD","K",k,range(i*1024,i*1024+16))]],{})
        a,b,read_a,read_b=s.launches
        s.launches=schedule([[a,read_a],[b,read_b]])
        self.assertEqual([m["depends_on"] for m,_ in s.launches],[[],[0],[],[2]])
        kernels,_=self.replay(s,[[0,1,2,3]])
        self.assertEqual(kernels[0]["first_cta_fs"],kernels[2]["first_cta_fs"])
        self.assertGreaterEqual(kernels[3]["first_cta_fs"],kernels[2]["finish_fs"])
        # 伪造前端元数据，原生检查仍应拒绝真正相交的未排序访问。
        read_a[0]["depends_on"]=[]
        self.replay(s,[[0,1,2,3]],fail="overlapping writable views")

    def test_overlapping_streams_share_one_fill(self):
        for route in ("local","direct","staged"):
            with self.subTest(route=route):
                s,x=self.fixture(route)
                for i in range(2):
                    s.events("read"+str(i),{"X":(x,2)},RES,[[access(0,"LOAD","X",x,list(range(16)))]],{})
                (a,b),rows=self.replay(s,[[0,1]],at=10000000000)
                self.assertEqual(rows[0]["read_B"],64)
                self.assertEqual(rows[0]["miss_B"],32)
                self.assertEqual(rows[0]["hit_B"]+rows[0]["merged_B"],32)
                self.assertEqual(rows[0]["hbf_submitted"],int(route!="local"))
                self.assertEqual(a["first_cta_fs"],b["first_cta_fs"])

class RequestLifecycle(unittest.TestCase):
    def setup_schedule(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        reqs=[dict(id=rid,arrival_ms=at,input_ids=[42]*512,tokens=512,decode_steps=n)
              for rid,n,at in (("a",0,0),("b",1,0),("c",0,1))]
        q=BatchRequests(dict(tokens=512,layers=1,decode_steps=1,requests=reqs,
                             max_running=2,kv_capacity=1025),tmp.name)
        class Model:
            def __init__(self):
                self.live_slots=[]
                self.next_step=0
            def release_kv(self):
                self.live_slots.clear()
        class Worker:
            def run_batch(self,jobs,now):
                for j in jobs:
                    j.model.live_slots.extend(j.slots)
                    j.model.next_step+=1
                return dict(start_fs=now,end_fs=now+10**11,hbf_read_B=0,hbf_submitted=0)
        q.device=Worker()
        def admit(rid):
            q.active[rid]=Model()
            q.history[rid]=[]
        q._admit=admit
        return q

    def step(self,q,ids,slots,phase="prefill",start=None):
        pre=phase=="prefill"
        m,past=(512,0) if pre else (1,512)
        batch=SimpleNamespace(batch_size=len(ids),request_info=lambda:[[m,past+int(not pre)]]*len(ids))
        return q.predict_step(batch,phase=phase,start_s=q.end/1e15 if start is None else start,
                              request_ids=ids,kv_slots=slots,request_slices=[(phase,m,past)]*len(ids),
                              token_ids=[[42]*512 if pre else [1] for _ in ids])

    def test_partial_retire_idle_and_reuse(self):
        q=self.setup_schedule()
        self.step(q,["a","b"],list(range(1,1025)))
        q.retire(["a"])
        self.assertEqual(set(q.owners),set(range(513,1025)))
        self.step(q,["b"],[1025],"decode")
        q.retire(["b"])
        self.assertFalse(q.retired)
        self.step(q,["c"],list(range(1,513)),start=.001)
        q.retire(["c"])
        self.assertTrue(q.retired)
        self.assertFalse(q.owners)
        self.assertEqual((q.end,q.forwards,q.max_batch),(1100000000000,4,2))

    def test_illegal_slot_and_early_retirement(self):
        for action in ("duplicate","reuse","early","regress","arrival"):
            with self.subTest(action=action):
                q=self.setup_schedule()
                self.step(q,["a","b"],list(range(1,1025)))
                with self.assertRaises(ValueError):
                    if action=="early":
                        q.retire(["b"])
                    elif action=="duplicate":
                        q.retire(["a","a"])
                    elif action=="arrival":
                        q.retire(["a"])
                        self.step(q,["c"],list(range(1,513)))
                    else:
                        self.step(q,["b"],[513 if action=="reuse" else 1025],"decode",
                                  0 if action=="regress" else None)
                self.assertTrue(q.failed)

    def test_sparse_rows_retire_without_erasing_another_request(self):
        from v5ir.forward import Forward
        f=Forward.__new__(Forward)
        s=f.session=Session()
        kv=[s.allocate("kv."+suffix,4*1024) for suffix in ("k","v")]
        s.budget=SimpleNamespace(step=None)
        for buf in kv:
            s.visible[buf.allocation]=[(buf.base,buf.base+4*2048)]
        f.failed=False
        f.limit=0
        f.next_step=1
        f.persistent=[({},kv)]
        f.live_slots=[2,0]
        f.occupied=set(f.live_slots)
        f.release_kv()
        for buf in kv:
            self.assertEqual(s.visible[buf.allocation],[(buf.base+2048,buf.base+4096),
                                                      (buf.base+6144,buf.base+8192)])
            with self.assertRaises(Unsupported):
                s._read(buf,buf.base,buf.base+2)
        with self.assertRaises(Unsupported):
            f.release_kv()

