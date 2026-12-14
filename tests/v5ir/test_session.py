"""Exercise address coverage, non-topological waits and one live memory timeline."""
import csv
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v5ir.checker import Buffer, Event
from v5ir.ir import Unsupported
from v5ir.runtime import GPU
from v5ir.session import Session, memory_rows, order_events

RES = dict(grid=[1,1,1], block=[32,1,1], registers=12, smem=0)


def access(i, kind, name, buf, offsets, deps=()):
    return Event(i,kind,set(deps),(),0,tensor=name,offsets=np.asarray(offsets),width=2,buffer=buf)


def transfer(s,name,x,y,ix,iy):
    ev = [access(0,"LOAD","X",x,ix),access(1,"STORE","Y",y,iy,[0])]
    s.events(name,dict(X=(x,2),Y=(y,2)),RES,[ev],dict(origin="fixture"))


class Semantics(unittest.TestCase):
    def test_transpose_and_indirect(self):
        b = Buffer(4096,1000)
        for indices in ([0,8,16,1,9,17,2,10,18],[20,21,7,8,7,8],[1,0,5,5],[7]):
            e = access(0,"LOAD","x",b,indices)
            decoded = [(a+j*st+o-4096)//2 for a,w,n,st in memory_rows(e)
                       for j in range(n) for o in range(0,w,2)]
            self.assertEqual(sorted(indices),sorted(decoded))
            if len(indices)==9:
                self.assertEqual(memory_rows(e),[(4096,6,3,16)])

    def test_wait_for_later_load(self):
        events = [Event(i,"ELEMENTWISE",deps,(),0,work=3)
                  for i,deps in enumerate([set(),{0,2},set()])]
        self.assertEqual([e.id for e in order_events(events)],[0,2,1])
        events[2].deps.add(1)
        with self.assertRaises(Unsupported):
            order_events(events)

    def test_sparse_publication_and_version(self):
        s=Session()
        x=s.allocate("x",8,external=True)
        tmp=s.allocate("scratch",8)
        y=s.allocate("output",8)
        transfer(s,"split",x,tmp,[0,1,2],[0,2,3])
        for bad in (tmp,replace(tmp,version=1),replace(tmp,base=0)):
            with self.assertRaises(Unsupported):
                transfer(s,"reduce",bad,y,[0,1],[0,1])
        with self.assertRaises(Unsupported):
            transfer(s,"overlap",x,tmp,[0],[2])
        transfer(s,"reduce",tmp,y,[0,2],[0,1])
        self.assertEqual(len(s.launches),2)

    def test_immutable(self):
        s=Session("direct")
        x=s.allocate("x",8,source=True,external=True)
        local=s.allocate("y",8,external=True)
        with self.assertRaises(Unsupported):
            transfer(s,"bad",local,x,[1],[0])
        with self.assertRaises(Unsupported):
            s.allocate("bad",8,external=True,source=True)

    def test_multidimensional_block(self):
        gpu=GPU()
        self.assertEqual(gpu.residency(dict(RES,block=[32,8,1])),gpu.residency(dict(RES,block=[256,1,1])))

    @unittest.skipUnless(os.environ.get("V5_WORKER"), "set V5_WORKER to test hardware execution")
    def test_shared_consumer(self):
        with tempfile.TemporaryDirectory() as tmp:
            for route in ("local","direct","staged"):
                s=Session(route)
                x=s.allocate("x",128,external=True,source=True)
                mid=s.allocate("mid",128)
                y=s.allocate("y",128)
                transfer(s,"producer",x,mid,range(128),range(128))
                transfer(s,"consumer",mid,y,range(128),range(128))
                path=Path(tmp)/route
                a,b=s.run(os.environ["V5_WORKER"],path,logged=1)
                self.assertEqual(a["hbf_submitted"],int(route!="local"))
                self.assertEqual(b["hit_B"],256)
                self.assertEqual(b["hbm_read_B"],0)
                with (path/"events.csv").open() as f:
                    log=list(csv.DictReader(f))
                self.assertEqual(len(log),4)
                for read,write in [(0,1),(2,3)]:
                    self.assertLessEqual(int(log[read]["done_fs"]),int(log[write]["ready_fs"]))


if __name__=="__main__":
    unittest.main()
