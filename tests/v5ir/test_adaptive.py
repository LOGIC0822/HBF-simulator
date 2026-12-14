"""Boundary rows, asynchronous arrivals and mixed Extend address ownership."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from v5ir.adaptive import covering_rows
from v5ir.attention import Capture, attention
from v5ir.concurrency import Work, packet
from v5ir.fused import BatchLayout
from v5ir.ir import Unsupported
from v5ir.import_batch import validate_workload
from v5ir.session import Session, split_reads


def mixed(prefix, width=129):
    session=object()
    def item(name, n, step, old, new):
        seq=SimpleNamespace(tokens=n,next_step=step,limit=6,session=session,failed=False,
                            prefix=prefix,live_slots=old,occupied=set(old),kv_capacity=1024)
        return Work(name,0 if name=="new" else 1,seq,[4]*len(new),new)
    return [item("new",width,0,[],list(range(400,400+width))),
            item("run",128,3,list(range(1,261,2)),[261])]


class RowBoundaries(unittest.TestCase):
    def test_ceil_bucket_not_nearest(self):
        for m,r in ((1,512),(511,512),(512,512),(513,1024),(1024,1024),
                    (1025,1536),(1537,2048),(2048,2048)):
            self.assertEqual(covering_rows(m,(512,1024,1536,2048)),r)
        for n in (0,-1,True,2049):
            with self.assertRaises(Unsupported):
                covering_rows(n)

    def test_mixed_history_excludes_current_kv(self):
        for prefix in (0,3,129):
            work=mixed(prefix)
            b=BatchLayout.bind(work,allow_mixed=True)
            self.assertTrue(b.mixed)
            self.assertEqual(b.queries,[129,1])
            self.assertEqual(b.positions,list(range(prefix,prefix+129))+[prefix+130])
            self.assertEqual(b.kvptr,[0,prefix,2*prefix+130])
            self.assertEqual(b.indices,list(range(prefix))*2+[prefix+i for i in range(1,261,2)])
            self.assertEqual(b.metadata()["logits_rows"],[128,129])
            self.assertEqual(b.contexts,[prefix+129,prefix+131])
            b.publish(work)
            self.assertEqual([j.model.next_step for j in work],[1,4])
            self.assertEqual(work[1].model.live_slots[-1],261)

    def test_invalid_mixed_admission(self):
        with self.assertRaises(Unsupported):
            BatchLayout.bind(mixed(0))
        with self.assertRaises(Unsupported):
            BatchLayout.bind(mixed(0)[::-1],allow_mixed=True)
        w=mixed(0)
        w[0].slots[0]=1
        with self.assertRaises(Unsupported):
            BatchLayout.bind(w,allow_mixed=True)


@unittest.skipUnless(all(os.getenv(name) for name in ("V5_RAGGED","V5_A100","V5_PLANS")),"needs paired TTIR and launch bundle")
class MixedAttention(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ["V5_RAGGED"])/"ir1024"

    def test_inferred_inputs_are_bounded(self):
        specs=[dict(tokens=1,arrival_ms=0),dict(tokens=2047,arrival_ms=0)]
        self.assertTrue(validate_workload(self.root,specs,2,adaptive=True))
        with self.assertRaises(Unsupported):
            validate_workload(self.root,specs,1,adaptive=True)
        with self.assertRaises(Unsupported):
            validate_workload(self.root,[*specs,dict(tokens=3,arrival_ms=1)],2,adaptive=True)

    def test_mixed_causal_reads_and_short_tail(self):
        from v5ir.adaptive import adapt_capture
        for prefix in (0,129):
            batch=BatchLayout.bind(mixed(prefix),allow_mixed=True)
            cap=Capture(self.root,1024)
            base=SimpleNamespace(archive=Path(os.environ["V5_A100"]),plans=Path(os.environ["V5_PLANS"]))
            full=SimpleNamespace(batch=batch,shared=base)
            adapt_capture(cap,full,self.root/"plans")
            s=Session()
            def buf(name,n):return s.allocate(name,n,external=True)
            def ctrl(name,data,w):return s.allocate(name,len(data),w,external=True,data=data)
            controls=dict(kvptr=ctrl("kp",batch.kvptr,4),qptr=ctrl("qp",batch.qptr,8),
                          indices=ctrl("ids",batch.indices,8))
            collected=[]
            s.ir=lambda name,doc,*args,**kw:collected.append(doc)
            m=130
            attention(s,cap,"att","prefill",buf("q",(m-1)*6144+4096),buf("k",m*1024),
                      buf("v",m*1024),buf("o",m*4096),query_stride=6144,batch=batch,
                      controls=controls,cached_k=buf("pk",(prefix+262)*1024),
                      cached_v=buf("pv",(prefix+262)*1024))
            doc,=collected
            for index,z,current,past in [(0,1,range(129),list(range(prefix))),
                                        (1,0,[129],batch.indices[prefix:])]:
                ops=doc.expand((index,0,z))
                for key in ("K","V"):
                    for suffix,ids in (("_Extend",current),("_Buffer",past)):
                        seen={int(i)//1024 for e in ops if e.tensor==key+suffix for i in e.offsets}
                        self.assertEqual(seen,set(ids))
                if prefix:
                    seg={k:(buf(k+"a"+str(index),prefix*1024),buf(k+"b"+str(index),262*1024))
                         for k in ("K_Buffer","V_Buffer")}
                    split=split_reads(ops,seg)
                    for k in seg:
                        self.assertEqual({int(i)//1024 for e in split if e.tensor==k+"_live" for i in e.offsets},
                                         set(range(1,261,2)) if index else set())
            self.assertEqual([e.tensor for e in doc.expand((1,0,1))],["qo_indptr"]*2+["kv_indptr"]*2)


@unittest.skipUnless(os.getenv("V5_WORKER") and os.getenv("V5_PLANS"),"needs replay worker and plans")
class EdgeWorker(unittest.TestCase):
    def test_splitk_and_unpartitioned_exact_counts(self):
        # Validate actual submitted bytes independently from the worker's mask calculation.
        from v5ir.hardware import RequestMemory
        s=Session()
        for name in ("kv.k","kv.v"):
            s.allocate(name,1024)
        s.budget=RequestMemory(s,SimpleNamespace(tokens=1,limit=0,layers=1))
        s.budget.begin(s,0)
        for rows,key in ((1,"gemm-ir-qkv512"),(127,"split-k-out"),(129,"split-k-down"),
                         (256,"gemm-ir-qkv512"),(513,"split-k-down1k")):
            plan=json.loads((Path(os.environ["V5_PLANS"])/(key+".json")).read_text())
            _,n,k=plan["shape"]
            bm,bn=plan["tile"][:2]
            z=plan["kernel"]["resources"]["grid"][2]
            tiles=((rows+bm-1)//bm)*(n//bn)
            tag="t"+str(rows)
            a=s.allocate(tag+"A",rows*k,external=True)
            b=s.allocate(tag+"B",n*k,external=True)
            c=s.allocate(tag+"C",rows*n)
            f=s.allocate(tag+"S",tiles*4,1) if z>1 else None
            if f:s.visible[f.allocation]=[(f.base,f.base+4*tiles)]
            s.gemm(tag,plan,a,b,c,flags=f,rows=rows)
            meta=s.launches[-1][0]
            meta["kind"]="KERNEL"
            self.assertEqual(meta["expected"]["write_B"],2*rows*n*z+(4*tiles*z if f else 0))
            self.assertEqual(meta["expected"]["flops"],2*tiles*bm*bn*k)
            self.assertEqual(meta["form"],"masked" if rows%bm else "regular")
            self.assertEqual(s.visible[c.allocation],[(c.base,c.base+2*rows*n)])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with (root/"plan.txt").open("w") as out:s.header(out,s.budget.limit,1,1,0)
            data=f"{len(s.launches)} 0\n"+"".join(packet([item],s.gpu) for item in s.launches)+"0\n"
            child=subprocess.run([os.environ["V5_WORKER"],"--stream","--parallel"],cwd=root,
                                 input=data,text=True,capture_output=True,timeout=180)
            self.assertEqual(child.returncode,0,child.stderr)
            with (root/"kernels.csv").open() as file:
                for (meta,_),actual in zip(s.launches,csv.DictReader(file),strict=True):
                    for field,want in meta["expected"].items():
                        self.assertEqual(int(actual[field]),want,(meta["kernel"],field))
