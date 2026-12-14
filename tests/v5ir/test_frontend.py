"""Self-contained unit tests, plus optional compiler and capture fixtures."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest

from v5ir.ir import Unsupported, validate, walk
from v5ir.checker import Bound, Buffer, Event, replay
from v5ir.program import serial_check
from v5ir.tiles import ampere_template
from v5ir.triton import parse, convert, pipeline
from cases import attention, compiled, offsets
import numpy as np


def reply(e,t):
    return [(0,e.nbytes,t+2)]


class Semantics(unittest.TestCase):
    def setUp(self):
        self.launch = dict(kernel="ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn",
                           grid=[1,1,1],block=[256,1,1],smem=147456,registers=238)
        self.doc = ampere_template(self.launch,7,9,134,order="grid")
        self.args = dict(A=Buffer(1<<20,7*134),B=Buffer(2<<20,9*134),C=Buffer(3<<20,63))
        self.pid = (0,0,0)

    def expand(self):
        return Bound(self.doc,[1]*3,self.args).expand(self.pid)

    def test_bounds_and_padding(self):
        ev = self.expand()
        for k,b in self.args.items():
            np.testing.assert_array_equal(offsets(ev,k),np.arange(b.count))
        self.assertEqual(sum(e.work for e in ev),3*2*128*256*64)
        self.assertEqual(len([n for n in walk(self.doc["body"]) if n["kind"]=="MATMUL"]),1)

    def test_missing_operand(self):
        self.doc["body"][-1]["args"][1] = "unknown"
        with self.assertRaises(Unsupported):
            validate(self.doc)

    def test_bad_carry(self):
        loop = next(n for n in self.doc["body"] if n["kind"]=="LOOP")
        loop["body"][-1]["args"].clear()
        with self.assertRaises(Unsupported):
            validate(self.doc)

    def test_refuse_unproven_splitk(self):
        self.launch["grid"][-1]=2
        with self.assertRaises(Unsupported):
            ampere_template(self.launch,7,9,134,order="grid")

    def test_readonly_source(self):
        self.args["C"]=replace(self.args["C"],placement="direct")
        with self.assertRaises(Unsupported):
            self.expand()

    def test_ambiguous_alias(self):
        self.args["C"]=replace(self.args["C"],base=1<<20)
        with self.assertRaises(Unsupported):
            self.expand()

    def test_no_speculation(self):
        with self.assertRaises(Unsupported):
            Bound(self.doc,[1]*3,self.args).expand(self.pid,limit=2)

    def test_bad_fragments(self):
        for reply_fn in [lambda e,t:[],lambda e,t:[(0,e.nbytes,t-1)],
                         lambda e,t:[(0,e.nbytes,t),(0,1,t+1)]]:
            with self.assertRaises(Unsupported):
                replay(self.expand(),reply_fn)

    def test_cycle(self):
        es = self.expand()
        es[0].deps.add(es[-1].id)
        with self.assertRaises(Unsupported):
            replay(es,reply)

    def test_reject_unknown_instruction(self):
        with self.assertRaisesRegex(Unsupported,"tt.atomic"):
            parse("module {\n tt.func public @k() {\n tt.atomic\n tt.return\n }\n}")

    def test_reject_unproven_async(self):
        with self.assertRaises(Unsupported):
            pipeline("ttg.async_copy_global_to_local ",self.doc["body"])

    def test_cross_launch_publication(self):
        def event(kind,version):
            return Event(0,kind,set(),(),0,tensor="view",offsets=np.arange(2),width=2,
                         buffer=Buffer(1<<20,2,allocation="tmp",version=version))
        producer = ("a",[[event("STORE",1)]],{"tmp"})
        consumer = ("b",[[event("LOAD",1)]],{"tmp"})
        log = serial_check([producer,consumer],reply)
        self.assertEqual(log[0]["end"],log[1]["start"])
        with self.assertRaises(Unsupported):
            serial_check([consumer,producer],reply)
        with self.assertRaises(Unsupported):
            serial_check([producer,("b",[[event("LOAD",2)]],{"tmp"})],reply)


@unittest.skipUnless(os.getenv("V5_OUT") and os.getenv("V5_A100"),"set both archive roots")
class RealArtifacts(unittest.TestCase):
    def setUp(self):
        self.sample = Path(os.environ["V5_OUT"])/"compiler"
        self.archive = Path(os.environ["V5_A100"])/"t2048"

    def test_capacity_and_specialization(self):
        spec = json.loads((self.sample/"inputs.json").read_text())[0]
        b = compiled(self.sample,spec)
        self.assertEqual(b.doc["resources"]["num_stages"],3)
        loop = next(n for n in b.doc["body"] if n["kind"]=="LOOP")
        self.assertEqual(loop["slots"],2)
        with self.assertRaises(Unsupported):
            Bound(b.doc,b.grid,dict(b.bind,K=95))
        # Same specialization, a shorter final block.
        short = Bound(b.doc,b.grid,dict(b.bind,K=80))
        self.assertEqual(offsets(short.expand((0,0,0)),"A").size,80*64)
        with self.assertRaises(Unsupported):
            Bound(b.doc,b.grid,dict(b.bind,B=Buffer(256,1))).expand((0,0,0))

    def test_delayed_second_fragment(self):
        spec = json.loads((self.sample/"inputs.json").read_text())[0]
        ev = compiled(self.sample,spec).expand((0,0,0))
        def fragments(e,t):
            return [(0,16,t+1),(16,e.nbytes-16,t+9)] if e.id==1 else reply(e,t)
        ts = replay(ev,fragments)
        self.assertEqual(ts[2][0],9)
        self.assertEqual(ts[4][0],0)
        self.assertEqual(ts[7][0],ts[2][1])

    def test_index_rebinding(self):
        b = attention(self.archive,"_fwd_grouped_kernel_stage1",259,3)
        ev1 = b.expand((0,1,0))
        tab = b.bind["kv_indices"]
        changed = dict(b.bind,kv_indices=replace(tab,data=tab.data[::-1]))
        ev2 = Bound(b.doc,b.grid,changed).expand((0,1,0))
        self.assertFalse(np.array_equal(offsets(ev1,"K_Buffer"),offsets(ev2,"K_Buffer")))
        self.assertEqual([e.nbytes for e in ev1],[e.nbytes for e in ev2])
        with self.assertRaises(Unsupported):
            Bound(b.doc,b.grid,dict(b.bind,kv_indices=replace(tab,data=None))).expand((0,1,0))
        with self.assertRaises(Unsupported):
            Bound(b.doc,b.grid,dict(b.bind,kv_indices=replace(tab,data=[tab.count]*tab.count))).expand((0,1,0))

    def test_prefill_guard(self):
        b = attention(self.archive,"_fwd_kernel",47)
        ev = Bound(b.doc,[1,32,2],b.bind).expand((0,0,1))
        self.assertTrue(all(e.tensor in ("qo_indptr","kv_indptr") for e in ev))

    def test_join_waits_for_both_inputs(self):
        b = attention(self.archive,"_fwd_grouped_kernel_stage1",513)
        ev = b.expand((0,1,0))
        dot = next(e for e in ev if e.kind=="MATMUL")
        value = next(e for e in ev if e.tensor=="V_Buffer")
        self.assertIn(value.id,dot.deps)
        ts = replay(ev,lambda e,t:[(0,e.nbytes,t+(15 if e==value else 1))])
        self.assertGreaterEqual(ts[dot.id][0],ts[value.id][1])


if __name__=="__main__":
    unittest.main()
