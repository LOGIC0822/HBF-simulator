"""Stack binding tests. The expensive full physical replay is a separate suite."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v5ir.attention import Capture
from v5ir.checker import Event
from v5ir.ir import Unsupported
from v5ir.qwen_layer import layer
from v5ir.session import Session
from verify_stack import binding_audit, check_plan, covers


class DecoderStack(unittest.TestCase):
    def test_contract(self):
        for kwargs in [dict(layers=i) for i in (0,37,True)] + [
                dict(decode_steps=3),dict(capacity=2049)]:
            with self.assertRaises(Unsupported):
                layer(None,None,None,512,**kwargs)

    def test_layer_specific_launch(self):
        nodes=[dict(kind="KERNEL",role="norm1",layer=j,kernel=kernel)
               for j,kernel in enumerate(["rmsnorm","fused_add_rmsnorm"])]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"t512"
            folder.mkdir()
            def make():
                (folder/"captured.json").write_text(json.dumps(dict(prefill={"512":dict(nodes=nodes)})))
                return Capture(folder.parent,512)
            cap=make()
            self.assertEqual(cap.node('prefill','norm1')['kernel'],'rmsnorm')
            self.assertEqual(cap.node('prefill','norm1',1)['kernel'],'fused_add_rmsnorm')
            with self.assertRaises(Unsupported):
                cap.node('prefill','norm1',2)
            nodes.append(nodes[-1].copy())
            with self.assertRaises(Unsupported):
                make()

    def test_range_guard(self):
        covers([(2,4),(0,3)],0,4)
        for spans in [[(0,3),(2,4)],[(0,1),(2,4)],[(0,5)]]:
            with self.assertRaises(AssertionError):
                covers(spans,0,4,unique=True)

    @unittest.skipUnless(os.getenv("V5_WORKER"),"requires a worker")
    def test_high_address_distinct_pages(self):
        # The full model crosses 4 GiB. Reusing the low 32 bits of an
        # address must not invent a hit, including on the partner path.
        for route in ("local","direct","staged"):
            with self.subTest(route=route), tempfile.TemporaryDirectory() as tmp:
                s=Session(route)
                w=s.allocate("weight",(1<<31)+2048,external=True,source=True)
                s.allocate("hidden",2048,external=True)
                for idx,offset in enumerate((0,1<<31,0,1<<31)):
                    ops=[Event(0,"LOAD",set(),(),0,tensor="W",offsets=offset+np.arange(2048),
                               width=2,buffer=w)]
                    s.events(str(idx),dict(W=(w,2)),dict(grid=[1,1,1],block=[32,1,1],
                             registers=32,smem=0),[ops],dict(origin="test"))
                records=s.run(os.environ["V5_WORKER"],Path(tmp)/route,logged=1)
                field="hbm_read_B" if route=="local" else "hbf_read_B"
                self.assertEqual([row[field] for row in records],[4096,4096,0,0])
                self.assertEqual([row["hit_B"] for row in records],[0,0,4096,4096])

    @unittest.skipUnless(all(os.getenv(k) for k in ("V5_A100","V5_PLANS","V5_OUT")),
                         "requires archived compiler, launch and GEMM inputs")
    def test_real_plans_and_crossed_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"plan"
            s=layer(Path(os.environ["V5_A100"]),Path(os.environ["V5_OUT"])/"compiler",
                    Path(os.environ["V5_PLANS"]),512,layers=2,decode_steps=2,
                    target="gate_up",route="staged")
            meta=s.prepare(d)
            cfg=dict(tokens=512,layers=2,decode_steps=2,route='staged',target='gate_up',kernels=74)
            self.assertEqual(binding_audit(meta,cfg)["kv_objects"],4)
            self.assertEqual(check_plan(d,meta,cfg),20)
            self.assertFalse((d/"summary.csv").exists())
            lookup={(m['step'],m['layer'],m['role']):m['views'] for m in meta['launches']}
            bad=lookup[2,1,'decode_attention_tiles']
            bad['K_Buffer']=lookup[2,0,'decode_attention_tiles']['K_Buffer']
            with self.assertRaises(AssertionError):
                binding_audit(meta,cfg)
            meta=json.loads((d/'run.json').read_text())
            meta['launches'][13]['views']['R']=meta['launches'][0]['views']['X']
            with self.assertRaises(AssertionError):
                binding_audit(meta,cfg)
