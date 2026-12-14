"""Shape-specific linear dispatch and request boundaries in a captured SGLang batch."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from v5ir.attention import Capture, attention
from v5ir.checker import Buffer
from v5ir.concurrency import Work
from v5ir.decode_gemm import layout
from v5ir.fused import BatchLayout
from v5ir.import_batch import DIMS,check_bundle,decode_names,select_bundle,validate_workload
from v5ir.ir import Unsupported
from v5ir.runtime import compile_plan
from v5ir.session import Session


def pair(step=0,prefix=0,b=2,n=512):
    session=object()
    jobs=[]
    for i in range(b):
        past=list(range(i,b*(n+step-1),b)) if step else []
        slots=[b*(n+step-1)+i] if step else list(range(i,b*n,b))
        seq=SimpleNamespace(next_step=step,limit=3,session=session,failed=False,tokens=n,
                            prefix=prefix,live_slots=past,kv_capacity=b*(n+3),occupied=set(past))
        jobs.append(Work(str(i),i,seq,[10+i]*len(slots),slots))
    return jobs


class PairBinding(unittest.TestCase):
    def test_separate_positions_and_logit_selection(self):
        for prefix in (0,3,129):
            jobs=pair(prefix=prefix)
            b=BatchLayout.bind(jobs)
            self.assertEqual(b.qptr,[0,512,1024])
            self.assertEqual(b.positions,list(range(prefix,prefix+512))*2)
            self.assertEqual(b.kvptr,[0,prefix,2*prefix])
            self.assertEqual(b.indices,list(range(prefix))*2)
            self.assertEqual(b.metadata()["logits_rows"],[511,1023])
            self.assertFalse(jobs[0].model.live_slots)
            b.publish(jobs)
            self.assertEqual(len(jobs[1].model.live_slots),512)
            self.assertEqual(jobs[1].model.next_step,1)

    def test_interleaved_kv_and_permuted_members(self):
        for step in (1,2,3):
            jobs=pair(step,3)[::-1]
            b=BatchLayout.bind(jobs)
            self.assertEqual(b.positions,[514+step]*2)
            self.assertEqual(b.qptr,[0,1,2])
            lo,bound,hi=b.kvptr
            self.assertEqual((lo,bound,hi),(0,515+step,2*(515+step)))
            a,c=b.indices[:bound],b.indices[bound:]
            self.assertEqual(set(a)&set(c),{0,1,2})
            self.assertEqual([a[-1],c[-1]],[jobs[0].slots[0]+3,jobs[1].slots[0]+3])

    def test_smaller_batch_keeps_interleaved_four_way_history(self):
        jobs=pair(1,7,4,512)[1::2]
        bound=BatchLayout.bind(jobs)
        self.assertEqual(bound.size,2)
        self.assertEqual(bound.kvptr,[0,520,1040])
        for k,job in enumerate(jobs):
            own=bound.indices[k*520+7:(k+1)*520]
            self.assertEqual(own,[7+i for i in job.model.live_slots+job.slots])

    def test_ignore_eos_admission_reserves_one_page_per_request(self):
        from v5ir.run_hisim import batch_headroom
        for b in (2,4,8,16):
            self.assertGreater(batch_headroom(b, False)-b,b)
            self.assertEqual(batch_headroom(b, True),7)
        self.assertEqual(batch_headroom(2,False),7)

    def test_no_silent_shape_or_slot_fallback(self):
        for mode in ("size","length","past","reuse","dup","session","capacity","id","step"):
            jobs=pair(1)
            with self.subTest(mode=mode),self.assertRaises(Unsupported):
                if mode=="size": jobs.pop()
                elif mode=="length": jobs[0].model.tokens=1024
                elif mode=="past": jobs[1].model.live_slots.pop()
                elif mode=="reuse": jobs[1].slots=[0]
                elif mode=="dup": jobs[1].slots=jobs[0].slots
                elif mode=="session": jobs[1].model.session=object()
                elif mode=="capacity": jobs[1].slots=[1030]
                elif mode=="id": jobs[1].rid=jobs[0].rid
                else: jobs[1].model.next_step+=1
                BatchLayout.bind(jobs)

    def test_gate_up_is_not_single_row_splitk(self):
        launch=dict(kernel="ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x3_tn",
                    grid=[192,1,1],block=[128,1,1],smem=73728,registers=158)
        self.assertEqual(layout(launch,[2,24576,4096]),(3,1,128))
        self.assertEqual(layout(launch,[3,24576,4096]),(3,1,128))
        for rows in (1,5,64):
            with self.assertRaises(Unsupported):
                layout(launch,[rows,24576,4096])


@unittest.skipUnless(os.getenv("V5_BATCH_IR"),"needs the real paired SGLang and GEMM captures")
class CapturedBatch(unittest.TestCase):
    b,n=2,512
    def setUp(self):
        if self.b==2 and self.n==512:
            self.root=Path(os.environ["V5_BATCH_IR"])
        else:
            self.root=Path(os.environ["V5_BATCH_SHAPES"])/f"b{self.b}t{self.n}"
        self.cap=Capture(self.root,self.n)

    def test_every_layer_and_exact_gemm_bounds(self):
        check_bundle(self.root)
        for role,name in decode_names(self.b).items():
            doc=json.loads((self.root/"plans"/(name+".json")).read_text())
            n,k=DIMS[role]
            graph,buf,events,changes=compile_plan(doc,"local",0)
            self.assertEqual(graph.shape,(self.b,n,k))
            self.assertEqual(sum(x.nbytes for x in events if x.tensor=="B")*len(changes),2*n*k)
            self.assertEqual(sum(x.nbytes for x in events if x.tensor=="A"),self.b*2*k)
            for x in (0,graph.gx-1):
                tile=graph.events(graph.rebind(dict(kernel=doc["kernel"]["name"],**doc["kernel"]["resources"]),buf),(x,0))
                observed=np.concatenate([e.addresses for e in tile if e.kind=="STORE"])
                want=buf["C"].base+2*(np.arange(self.b)[:,None]*n+x*graph.bn+np.arange(graph.bn))
                np.testing.assert_array_equal(np.sort(observed),np.sort(want.ravel()))

    def probe(self,step):
        # Interleave even/odd slots. Probe actual, bound TTIR at both ends of a sequence.
        jobs=pair(step,b=self.b,n=self.n)
        bound=BatchLayout.bind(jobs)
        s=Session()
        def buf(name,n):
            return s.allocate(name,n,external=True)
        def control(name,data,w):
            return s.allocate(name,len(data),w,external=True,data=data)
        keys=dict(kvptr=control("kvptr",bound.kvptr,4),indices=control("indices",bound.indices or [0]*self.b,8))
        if step: keys["splits"]=control("splits",[8]*self.b,4)
        else: keys["qptr"]=control("qptr",bound.qptr,8)
        docs=[]
        s.ir=lambda name,doc,*args,**kw:docs.append(doc)
        m=self.b*(1 if step else self.n)
        count=self.b*(self.n+3) if step else m
        attention(s,self.cap,"att","decode" if step else "prefill",buf("q",(m-1)*6144+4096),
                  buf("k",count*1024),buf("v",count*1024),buf("out",m*4096),
                  query_stride=6144,batch=bound,controls=keys)
        return docs

    def test_prefill_causal_windows_do_not_cross_requests(self):
        doc,=self.probe(0)
        for i in range(self.b):
            for z in (0,self.n//128-1):
                events=doc.expand((i,0,z))
                for tensor in ("K_Extend","V_Extend"):
                    rows={int(v)//1024 for e in events if e.tensor==tensor for v in e.offsets}
                    self.assertEqual(rows,set(range(i*self.n,i*self.n+(z+1)*128)))
                rows={int(v)//4096 for e in events if e.tensor=="O_Extend" for v in e.offsets}
                self.assertEqual(rows,set(range(i*self.n+128*z,i*self.n+128*(z+1))))

    def test_decode_never_crosses_kv_or_partial_results(self):
        tile,merge=self.probe(1)
        for i in range(self.b):
            ops=[e for z in range(8) for e in tile.expand((i,0,z))]
            for t in ("K_Buffer","V_Buffer"):
                rows={int(v)//1024 for e in ops if e.tensor==t for v in e.offsets}
                self.assertEqual(rows,set(range(i,self.b*(self.n+1),self.b)))
            partials={int(v)//(32*8*128) for e in ops if e.tensor=="Att_Out" for v in e.offsets}
            self.assertEqual(partials,{i})
            rows={int(v)//4096 for e in merge.expand((i,0,0)) if e.tensor=="O" for v in e.offsets}
            self.assertEqual(rows,{i})


@unittest.skipUnless(os.getenv("V5_DYNAMIC"), "needs three-row GEMM and SGLang traces")
class ThreeRequests(CapturedBatch):
    b,n=3,512

    def setUp(self):
        self.root=Path(os.environ["V5_DYNAMIC"])/"b3"
        self.cap=Capture(self.root,self.n)


@unittest.skipUnless(os.getenv("V5_BATCH_SHAPES"),"needs shape captures")
class LongPair(CapturedBatch):
    b,n=2,1024


@unittest.skipUnless(os.getenv("V5_BATCH_SHAPES"),"needs shape captures")
class FourRequests(CapturedBatch):
    b,n=4,512

    def test_retirement_width_is_checked_before_execution(self):
        specs=[dict(tokens=512,arrival_ms=0,decode_steps=d) for d in (0,1,0,2)]
        validate_workload(self.root,specs,4)
        self.assertEqual(select_bundle(self.root,2,512),self.root/"b2")
        for field,x in [("decode_steps",2),("arrival_ms",1),("tokens",1024)]:
            mixed=[dict(s) for s in specs]
            mixed[0][field]=x
            with self.subTest(field=field),self.assertRaises(Unsupported):
                validate_workload(self.root,mixed,4)
        with self.assertRaises(Unsupported):
            validate_workload(self.root,specs,2)
        with self.assertRaises(Unsupported):
            select_bundle(self.root,2,1024)
