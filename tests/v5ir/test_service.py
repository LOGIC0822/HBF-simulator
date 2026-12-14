"""Component checks for v5 session service descriptors and issue boundaries."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v5ir.checker import Event
from v5ir.ir import Unsupported
from v5ir.qwen_layer import paired_heads
from v5ir.runtime import GPU
from v5ir.session import Session, SERVICE
from v5ir.triton import annotate_local_tiles


def descriptor(kind, **kwargs):
    return dict(kind=kind, args=[], **kwargs)


def nodes(w):
    return [Event(i,"LOAD",set(),(),0,tensor='W',offsets=np.arange(128),width=2,buffer=w)
            for i in range(2)]


class Service(unittest.TestCase):
    def test_grid_stride(self):
        for n in (512,1024,2048):
            ids=np.concatenate([paired_heads(n*40,1728,j) for j in range(1728)])
            np.testing.assert_array_equal(np.sort(ids),np.arange(n*40))
            self.assertEqual(ids[8],1728*8)

    def test_explicit_layout(self):
        layout="""#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
%a = ttg.local_load %x
%b = ttg.convert_layout %y
%z = tt.dot %a, %b, %init : tensor<16x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<128x32xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>"""
        body=[descriptor("MATMUL"),descriptor("REDUCE",axis=1)]
        annotate_local_tiles(layout,body)
        self.assertEqual(body[0]["local_tile"]["read"],[True,False])
        self.assertEqual(body[1]["row_warps"],4)
        missing=[descriptor("MATMUL")]
        annotate_local_tiles("",missing)
        self.assertNotIn("local_tile",missing[0])

    def test_reject_bad_settings(self):
        for key,value in [('direction_run_grants',33),('entry_ns',-1),
                          ('sfu_per_cycle',0),('immutable_merge_B',8192)]:
            with self.assertRaises(Unsupported):
                Session(service={**json.loads(SERVICE.read_text()),key:value})

    @unittest.skipUnless(os.getenv('V5_WORKER'),'requires worker')
    def test_fanout_lifetime_and_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            for route in ('local','direct','staged'):
                s=Session(route,gpu=GPU(sms=2))
                w=s.allocate('W',128,source=True,external=True)
                s.allocate('local',128,external=True)
                res=dict(grid=[2,1,1],block=[32,1,1],registers=16,smem=0)
                for i in range(2):
                    s.events(str(i),{'W':(w,2)},res,[nodes(w),nodes(w)],dict(origin="test"))
                d=Path(tmp)/route
                a,b=s.run(os.environ['V5_WORKER'],d,logged=2)
                for result in (a,b):
                    self.assertEqual(result['read_B'],1024)
                    self.assertEqual(result['sm_joined_B'],512)
                    self.assertEqual(result['hit_B']+result['merged_B']+result['miss_B'],512)
                self.assertEqual(a['hbf_submitted'],int(route!='local'))
                self.assertEqual(b['hbf_submitted'],0)
                with (d/'events.csv').open() as f:
                    log=list(csv.DictReader(f))
                self.assertEqual(len(log),8)
                for i in range(2):
                    for sm in ('0','1'):
                        times=[row for row in log if int(row['pass'])==i and row['sm']==sm]
                        self.assertEqual(len(times),2)
                        self.assertEqual(times[0]['done_fs'],times[1]['done_fs'])
                        self.assertEqual(int(times[0]['ready_fs']),s.service['entry_ns']*10**6)

    @unittest.skipUnless(os.getenv('V5_WORKER'),'requires worker')
    def test_compute_boundaries(self):
        # One tile has two K fragments. Its successor cannot observe
        # the first completed fragment as a finished matrix product.
        s=Session()
        s.allocate('local',16,external=True)
        res=dict(grid=[1,1,1],block=[128,1,1],registers=16,smem=0)
        ops=[Event(0,'MATMUL',set(),(),0,work=65536,local_read=16384,local_write=4096,k_fragments=2),
             Event(1,'ELEMENTWISE',{0},(),0,work=256,fn="exp"),
             Event(2,'REDUCE',{1},(),0,work=255,reduction_lanes=4,reduction_warps=4)]
        s.events('dot',{'in':(s.allocate('anchor',1,external=True),2)},res,[ops],dict(origin='test'))
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'out'
            a,=s.run(os.environ['V5_WORKER'],out,logged=1)
            self.assertEqual(a['sfu_cycles'],18)
            self.assertEqual(a['shared_cycles'],128+32+41)
            self.assertEqual(a['tree_cycles'],4*24+2*41)
            with (out/'events.csv').open() as f:
                dot,exp,red=csv.DictReader(f)
            self.assertGreaterEqual(int(dot['done_fs'])-int(dot['ready_fs']),
                                    (201+30+16)*10**15//s.gpu.clock_hz)
            self.assertEqual(exp['ready_fs'],dot['done_fs'])
            self.assertEqual(red['ready_fs'],exp['done_fs'])
