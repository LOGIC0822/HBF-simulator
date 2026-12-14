"""CTA-private traffic and successful Split-K handshakes."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from cases import attention
from v5ir.checker import Event
from v5ir.ir import Unsupported
from v5ir.session import Session, ReplayPolicy, flag_events, order_events
from v5ir.spill import SpillFrames, FRAME, STACK, PREFILL
from v5ir.attention import Capture

class LocalTraffic(unittest.TestCase):
    def test_invalid_profiles(self):
        for kwargs in (dict(spills="unknown"), dict(split_flags=1)):
            with self.assertRaises(Unsupported):
                Session(policy=ReplayPolicy(**kwargs))

    @unittest.skipUnless(os.environ.get("V5_A100"),"requires the captured SASS profile")
    def test_stack_multiset_and_dependencies(self):
        root=Path(os.environ["V5_A100"])
        cap=Capture(root,512)
        doc,res=cap.triton("prefill","prefill_attention")
        self.assertEqual((cap.cubins[doc["name"]],doc["source"]["hashes"]["ttir"]),PREFILL)
        for past in (0,64):
            graph=attention(root/"t512","_fwd_kernel",512,prefix=past)
            for variant in ("all","scheduled"):
                s=Session(policy=ReplayPolicy(spills=variant))
                f=SpillFrames(s,"kernel",res,PREFILL[0])
                for block in range(4):
                    cta=block*32
                    raw=graph.expand((0,0,block))
                    ordered=order_events(f.lower(cta,raw))
                    history={}
                    touched=set()
                    loaded=stored=0
                    for e in ordered:
                        history[e.id]=set(e.deps).union(*(history[d] for d in e.deps))
                        if e.tensor!=STACK:
                            continue
                        lo=e.offsets[0]-cta*FRAME
                        hi=lo+e.offsets.size
                        self.assertTrue(0<=lo<hi<=FRAME)
                        if e.kind=="STORE":
                            stored+=e.nbytes
                            touched.update(range(lo,hi))
                        else:
                            loaded+=e.nbytes
                            writes=[d for d in ordered if d.kind=="STORE" and d.tensor==STACK and
                                    d.id in history[e.id] and d.offsets[0]<=e.offsets[0]
                                    and d.offsets[-1]>=e.offsets[-1]]
                            self.assertTrue(writes)
                    self.assertEqual(len(touched),FRAME)
                    self.assertEqual(stored,30*1024)
                    self.assertEqual(loaded,(18+12*(block+(variant=="all")))*1024)
                self.assertFalse(s.visible["kernel.stack"])

    def test_splitk_waits_only_at_epilogue(self):
        s=Session()
        flags=s.allocate("init",4,1)
        a=[Event(0,"STORE",set(),(0,),0,tensor="C"),
           Event(1,"STORE",set(),(0,),0,tensor="C"),
           Event(2,"LOAD",set(),(1,),0,tensor="B"),
           Event(3,"LOAD",{0,1,2},(1,),0,tensor="C"),
           Event(4,"STORE",{3},(1,),0,tensor="C")]
        actual=flag_events(a,2,flags)
        self.assertEqual([(e.kind,e.tensor) for e in actual],
                         [("STORE","C"),("STORE","C"),("STORE","S"),("LOAD","B"),
                          ("LOAD","S"),("LOAD","C"),("STORE","C"),("STORE","S")])
        self.assertEqual(actual[2].deps,{0,1})
        self.assertEqual(actual[3].deps,set())
        self.assertIn(2,actual[4].deps)
        self.assertIn(4,actual[5].deps)
        self.assertEqual(actual[7].deps,{6})
        self.assertEqual([e.nbytes for e in actual if e.tensor=="S"],[4]*3)
        with self.assertRaises(Unsupported):
            flag_events(a[:3],2,flags)

    @unittest.skipUnless(os.environ.get("V5_PLANS"),"requires archived GEMM inputs")
    def test_splitk_tile_address_and_ready_order(self):
        from test_session import RES
        plan=json.loads((Path(os.environ["V5_PLANS"])/"split-k-gate.json").read_text())
        m,n,k=plan["shape"]
        count=plan["kernel"]["resources"]["grid"][0]
        s=Session()
        a=s.allocate("input",m*k,external=True)
        b=s.allocate("weight",n*k,external=True)
        c=s.allocate("result",m*n)
        flags=s.allocate("flags",4*count,1)
        with self.assertRaisesRegex(Unsupported,"before publication"):
            s.gemm("test",plan,a,b,c,flags=flags)
        s.events("init",dict(C=(flags,1)),RES,[[Event(0,"STORE",set(),(),0,tensor="C",
                 offsets=np.arange(flags.count),buffer=flags,width=1)]],{})
        s.gemm("test",plan,a,b,c,flags=flags)
        launch=s.launches[-1][0]
        self.assertEqual(launch["expected"]["write_B"],4*m*n+8*count)
        self.assertEqual(launch["source"]["semaphore"]["acquires"],count)
        if "V5_WORKER" not in os.environ:
            return
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"trace"
            s.run(os.environ["V5_WORKER"],d,logged=2)
            with (d/"events.csv").open() as fh:
                ev=[row for row in csv.DictReader(fh) if row["pass"]=="1"]
            for i in (0,1):
                data=[e for e in ev if int(e["tile"])==i]
                flags_op=[e for e in data if e["tensor"]=="S"]
                self.assertEqual([e["kind"] for e in flags_op],["STORE","LOAD","STORE"])
                self.assertTrue(all(int(e["first_address"])==flags.base+i*4 for e in flags_op))
                for prev,nxt in zip(flags_op,flags_op[1:]):
                    self.assertLessEqual(int(prev['done_fs']),int(nxt['ready_fs']))
                for e in data:
                    if e['tensor']=="C" and e['kind']=="LOAD":
                        self.assertGreaterEqual(int(e['ready_fs']),int(flags_op[1]['done_fs']))
            lines=(d/"plan.txt").read_text().splitlines()
            i=next(i for i,t in enumerate(lines) if t.startswith('test regular'))
            start=i+int(lines[i].split()[3])+2
            v=lines[start+1].split()
            v[3]=lines[start].split()[3]
            lines[start+1]=" ".join(v)
            (d/"plan.txt").write_text("\n".join(lines)+"\n")
            q=subprocess.run([os.environ["V5_WORKER"]],cwd=d,capture_output=True)
            self.assertNotEqual(q.returncode,0)
            self.assertIn(b"semaphore",q.stdout+q.stderr)

