"""In-memory cases for the common schedule. No GPU or external files."""
from copy import deepcopy
from dataclasses import replace
import unittest

from v5ir import tile_plan, trace_rules
from v5ir.checker import Buffer, replay
from v5ir.compact import TileGraph
from v5ir.ir import Unsupported, fingerprint
from v5ir.tiles import tn_kernel


class TileSemantics(unittest.TestCase):
    def setUp(self):
        self.shape = (128,256,256)
        self.launch = dict(kernel="synthetic",grid=[1,1,1],block=[256,1,1],
                           smem=147456,registers=238)
        self.alloc = {t:Buffer((i+1)<<22,n) for i,(t,n) in enumerate(
            zip("ABC",(128*256,256*256,128*256)))}
        doc = tn_kernel(self.launch,self.shape,(128,256,64),"grid",
                        source=dict(producer="test only"))
        def pattern(at,gate,wait,last):
            return dict(issue=[at]*12,preceding_gates=[gate]*12,wait=wait,last_shared_read=last)
        raw = dict(steps=4,slots=3,stripe_rows=32,hmma_per_step=128,order_digest="fixture",
                   prologue=[pattern(0,0,0,80)],steady=pattern(-128,-1,0,80))
        self.plan = trace_rules.full(doc,self.shape,raw,{})

    def test_wait_propagation(self):
        g = TileGraph(self.plan,self.launch,self.alloc)
        ev = g.events(g.rebind(self.launch,self.alloc),(0,0))
        times = replay(ev,lambda e,t:[(0,e.nbytes,t+(35 if e.id==0 else 1))])
        dot = next(e.id for e in ev if e.kind=="MATMUL")
        self.assertEqual(times[dot][0],35)
        self.assertEqual(times[12][0],0)

    def test_no_implicit_kernel_dispatch(self):
        g = TileGraph(self.plan,self.launch,self.alloc)
        for mode in ("local","staged","direct"):
            args = dict(self.alloc,B=replace(self.alloc["B"],placement=mode))
            ev = g.events(g.rebind(self.launch,args),(0,0))
            self.assertEqual(ev[0].buffer.placement,mode)
            self.assertEqual(sum(e.work for e in ev),2*128*256*256)

    def test_malformed_semantics_with_fresh_digest(self):
        for key in ("rows","after","at","slots","cut","reduction","window","output"):
            with self.subTest(key=key):
                plan = deepcopy(self.plan)
                p = plan["schedule"]
                read = p["steady"]["reads"][0]
                if key=="rows": read[key][1] = 0
                if key=="after": read[key] = -2
                if key=="at": read[key] = 5
                if key=="slots": p[key] = plan["tile"][3] = 2
                if key=="cut": plan["partitions"][1] -= 64
                if key=="reduction": plan["epilogue"]["reduction"] = [16]
                if key=="window": plan["epilogue"]["prior_window"] = 0
                if key=="output": plan["epilogue"]["groups"][0].pop()
                plan.pop("digest")
                plan["digest"] = fingerprint(plan)
                with self.assertRaises(Unsupported):
                    tile_plan.bind(plan,self.launch,self.shape,self.alloc)

    def test_binding_and_digest(self):
        b = tile_plan.bind(self.plan,self.launch,self.shape,self.alloc)
        with self.assertRaises(Unsupported):
            tile_plan.events(self.plan,b,(0,0,1))
        with self.assertRaises(Unsupported):
            tile_plan.bind(self.plan,self.launch,self.shape,
                           dict(self.alloc,C=replace(self.alloc["C"],placement="direct")))
        self.plan["schedule"]["steady"]["reads"][0]["at"] += 1
        with self.assertRaises(Unsupported):
            tile_plan.events(self.plan,b,(0,0))

    def test_grouped_coordinates(self):
        from v5ir.tiles import coordinate, infer_order
        from v5ir.checker import Bound
        # Three groups of two rows. Columns reverse only for the middle pair.
        launch = dict(self.launch,grid=[3,6,1])
        observed = [(r,j) for start in (0,2,4)
                    for j in ([2,1,0] if start==2 else [0,1,2]) for r in (start,start+1)]
        coords = {(i%3,i//3):v for i,v in enumerate(observed)}
        rule,_ = infer_order(coords,3,6)
        self.assertEqual(rule,dict(group_m=2,reverse_odd=True))
        doc = tn_kernel(launch,(768,768,64),(128,256,64),rule,source=dict(producer="test"))
        b = Bound(doc,launch["grid"],dict(A=Buffer(1<<22,768*64), B=Buffer(2<<22,768*64),
                                         C=Buffer(3<<22,768*768)))
        for (x,y),(i,j) in coords.items():
            self.assertEqual(coordinate(rule,x,y,3,6),(i,j))
            self.assertEqual(b.expand((x,y,0))[-1].offsets[0],i*128*768+j*256)
        coords[0,0]=coords[1,0]
        with self.assertRaises(Unsupported):
            infer_order(coords,3,6)


    def test_truncated_row_group(self):
        from v5ir.tiles import coordinate, infer_order
        from v5ir.checker import Bound
        # Three rows then two. Reverse just the two-row tail.
        expected = [(r,j) for rr,cols in ((range(3),range(4)),(range(3,5),reversed(range(4))))
                    for j in cols for r in rr]
        coords = {(i%4,i//4):v for i,v in enumerate(expected)}
        rule,_ = infer_order(coords,4,5)
        self.assertEqual(rule,dict(group_m=3,reverse_odd=True))
        launch = dict(self.launch,grid=[4,5,1])
        doc = tn_kernel(launch,(640,1024,64),(128,256,64),rule,source=dict(producer="test"))
        b = Bound(doc,launch["grid"],dict(A=Buffer(1<<22,640*64), B=Buffer(2<<22,1024*64),
                                         C=Buffer(3<<22,640*1024)))
        for (x,y),(i,j) in coords.items():
            self.assertEqual(coordinate(rule,x,y,4,5),(i,j))
            self.assertEqual(b.expand((x,y,0))[-1].offsets[0],i*128*1024+j*256)
