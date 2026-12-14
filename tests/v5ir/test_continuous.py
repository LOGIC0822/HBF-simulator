"""Captured unequal Prefill, disjoint KV histories and staggered admission."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from v5ir.attention import Capture, attention
from v5ir.concurrency import Work
from v5ir.fused import BatchLayout
from v5ir.import_batch import lengths_for, validate_workload
from v5ir.ir import Unsupported
from v5ir.session import Session
from v5ir.spill import SpillFrames
from v5ir.workload import bind_samples, samples


def jobs(steps, prefix=0):
    session=object()
    result=[]
    for i,(n,step) in enumerate(zip((256,768),steps,strict=True)):
        old=list(range(i,2*(n+step-1),2)) if step else []
        slots=[2*len(old)+i] if step else list(range(i,2*n,2))
        model=SimpleNamespace(tokens=n,limit=4,session=session,prefix=prefix,failed=False,
                              kv_capacity=1600,live_slots=old,next_step=step,occupied=set(old))
        result.append(Work(str(i),i,model,[12]*len(slots),slots))
    return result


class VariableLayout(unittest.TestCase):
    def test_unequal_positions(self):
        b=BatchLayout.bind(jobs([0,0],3)[::-1])
        self.assertEqual(b.qptr,[0,768,1024])
        self.assertEqual(b.metadata()["logits_rows"],[767,1023])
        self.assertEqual(b.positions,list(range(3,771))+list(range(3,259)))
        self.assertEqual(b.indices,[0,1,2]*2)

    def test_per_request_decode_ordinal(self):
        work=jobs([3,1],3)
        b=BatchLayout.bind(work)
        self.assertEqual(b.positions,[261,771])
        self.assertEqual(b.kvptr,[0,262,1034])
        self.assertEqual(set(b.indices[:262])&set(b.indices[262:]),{0,1,2})
        b.publish(work)
        self.assertEqual([j.model.next_step for j in work],[4,2])
        self.assertEqual([len(j.model.live_slots) for j in work],[259,769])

    def test_inconsistent_inputs_rejected(self):
        with self.assertRaises(Unsupported):
            BatchLayout.bind(jobs([1,0]))
        work=jobs([3,1])
        work[0].slots=[work[1].model.live_slots[-1]]
        with self.assertRaises(Unsupported):
            BatchLayout.bind(work)
        for lengths in ([128,768],[512,512],[256,767,1]):
            with self.assertRaises(Unsupported):
                lengths_for(dict(requests=2,tokens=768,lengths=lengths))

    def test_reordered_sampling_is_scoped_to_one_batch(self):
        a,b=(SimpleNamespace(rid="a",output_ids=[91,92]),SimpleNamespace(rid="b",output_ids=[]))
        tokens={"a":[91,92,93],"b":[23]}
        with bind_samples(tokens,[b,a]):
            self.assertEqual(samples(2),[23,93])
            with self.assertRaises(ValueError):
                samples(2)
        with self.assertRaises(ValueError),bind_samples(tokens,[a]):
            samples(2)
        with self.assertRaises(ValueError):
            samples(1)
        with self.assertRaises(ValueError),bind_samples({},[b]):
            self.fail("missing sample accepted")


@unittest.skipUnless(os.getenv("V5_RAGGED"),"needs captured unequal prompts")
class CapturedRagged(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ["V5_RAGGED"])/"ir768"
        self.cap=Capture(self.root,768)

    def test_repeated_first_decode_reuses_space_with_fresh_ids(self):
        from unittest.mock import patch
        from v5ir.concurrency import BatchDevice
        from v5ir.hardware import RequestMemory
        session=Session()
        model=SimpleNamespace(tokens=1,limit=0,layers=1,memory=[],session=session)
        for name in ("kv.k","kv.v"):
            session.allocate(name,1024)
        session.budget=RequestMemory(session,model)
        temporary=[]
        def segments(ids,kv_slots):
            temporary.append(session.allocate("decode1.in.ids",len(ids),8))
            yield from ("input",0,"output")
        device=object.__new__(BatchDevice)
        device.__dict__.update(model=model,clock=0,group_index=0,count=0,records=[],compiler=None,
                               mode="serial",dirty=0,batch_ir=self.root,write=lambda *args:None,
                               _submit=lambda groups:None)
        with patch.object(BatchLayout,"forward",return_value=SimpleNamespace(segments=segments)):
            for ordinals in ([1],[2,1],[3,1]):
                work=jobs(ordinals if len(ordinals)==2 else [1,1])[:len(ordinals)]
                work[0].model.segments=segments
                device._run(work,0)
        self.assertEqual(len({b.base for b in temporary}),1)
        self.assertEqual(len({b.allocation for b in temporary}),3)
        self.assertTrue(all(b.allocation not in session.visible for b in temporary))

    def test_workload_preflight(self):
        specs=[dict(tokens=n,arrival_ms=0,decode_steps=1) for n in (768,256)]
        self.assertFalse(validate_workload(self.root,specs,2))
        specs[0]["arrival_ms"]=1
        with self.assertRaises(Unsupported):
            validate_workload(self.root,specs,2)
        specs[0]["arrival_ms"]=0
        specs[0]["tokens"]=512
        with self.assertRaises(Unsupported):
            validate_workload(self.root,specs,2)

    def probe(self,steps):
        b=BatchLayout.bind(jobs(steps))
        s=Session()
        def buf(name,n):
            return s.allocate(name,n,external=True)
        def control(name,data,w):
            return s.allocate(name,len(data),w,external=True,data=data)
        keys=dict(kvptr=control("kvptr",b.kvptr,4),indices=control("indices",b.indices or [0]*2,8))
        if b.step: keys["splits"]=control("splits",[8]*2,4)
        else: keys["qptr"]=control("qptr",b.qptr,8)
        docs=[]
        s.ir=lambda name,doc,*args,**kw:docs.append(doc)
        m=b.qptr[-1]
        count=1600 if b.step else m
        attention(s,self.cap,"att","decode" if b.step else "prefill",buf("q",(m-1)*6144+4096),
                  buf("k",count*1024),buf("v",count*1024),buf("out",m*4096),
                  query_stride=6144,batch=b,controls=keys)
        return s,docs

    def test_inactive_tiles_only_read_control_pointers(self):
        s,(doc,)=self.probe([0,0])
        frames=SpillFrames(s,"attention",self.cap.node("prefill","prefill_attention"),"test")
        for z in range(2,6):
            ops=doc.expand((0,0,z))
            self.assertEqual([e.tensor for e in ops],["qo_indptr"]*2+["kv_indptr"]*2)
            self.assertIs(frames.lower(z,ops),ops)
        self.assertEqual(frames.info["write_B"],0)
        for i,z,first,end in ((0,1,0,256),(1,0,256,384),(1,5,256,1024)):
            events=doc.expand((i,0,z))
            for tensor in ("K_Extend","V_Extend"):
                rows={int(v)//1024 for e in events if e.tensor==tensor for v in e.offsets}
                self.assertEqual(rows,set(range(first,end)))

    def test_unequal_decode_never_reads_other_sequence(self):
        _,(tile,merge)=self.probe([3,1])
        for i,n in enumerate((259,769)):
            events=[e for z in range(8) for e in tile.expand((i,0,z))]
            for t in ("K_Buffer","V_Buffer"):
                rows={int(v)//1024 for e in events if e.tensor==t for v in e.offsets}
                self.assertEqual(rows,set(range(i,2*n,2)))
            self.assertEqual({int(v)//(32*8*128) for e in events if e.tensor=="Att_Out" for v in e.offsets},{i})
            self.assertEqual({int(v)//4096 for e in merge.expand((i,0,0)) if e.tensor=="O" for v in e.offsets},{i})


@unittest.skipUnless(os.getenv("V5_BATCH_SHAPES"),"needs equal pair capture")
class ArrivalQueue(unittest.TestCase):
    def test_replenishment(self):
        ir=Path(os.environ["V5_BATCH_SHAPES"])/"b2t512"
        specs=[dict(tokens=512,arrival_ms=k,decode_steps=2) for k in range(3)]
        self.assertTrue(validate_workload(ir,specs,2))
        specs[2]["tokens"]=1024
        with self.assertRaises(Unsupported):
            validate_workload(ir,specs,2)
