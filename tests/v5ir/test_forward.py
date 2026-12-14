"""Independent checks for streaming, segmented KV and physical placement."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v5ir.checker import Buffer, Event
from v5ir.forward import Forward, VOCAB
from v5ir.ir import Unsupported
from v5ir.live import DeviceSession, read_placement
from v5ir.session import Session, split_reads
from test_session import access, transfer


class Incremental(unittest.TestCase):
    def test_fragment_dependencies(self):
        prefix=Buffer(0,3,placement="direct")
        live=Buffer(4096,7)
        x=Buffer(8192,10)
        seg={"K":(prefix,live)}
        load=access(0,"LOAD","K",x,[2,3,9,4,2])
        consumer=Event(1,"ELEMENTWISE",{0,2},(),0,work=5)
        other=access(2,"LOAD","K",x,[7])
        ops=split_reads([load,consumer,other],seg)
        self.assertEqual(ops[2].deps,{0,1,3})
        self.assertEqual(ops[0].offsets.tolist(),[2,2])
        self.assertEqual(ops[1].offsets.tolist(),[0,6,1])
        self.assertEqual(ops[3].offsets.tolist(),[4])
        for bad in (access(0,"LOAD","K",x,[10]),access(0,"STORE","K",x,[2])):
            with self.assertRaises(Unsupported):
                split_reads([bad],seg)

    @unittest.skipUnless(all(os.getenv(k) for k in ("V5_OUT","V5_A100","V5_PLANS")),
                         "requires captured kernels")
    def test_sparse_kv(self):
        model=Forward(os.environ["V5_A100"],Path(os.environ["V5_OUT"])/"compiler",
                      os.environ["V5_PLANS"],512,1,3,prefix=3,placement={"L0.kv":"direct"})
        with tempfile.TemporaryDirectory() as tmp:
            with DeviceSession(model,Path(tmp)/"plan",None) as d:
                for bad in ([2]*512,list(range(4,516)),[-1]+list(range(511))):
                    with self.assertRaises(Unsupported):
                        d.forward([0]*512,kv_slots=bad)
                d.forward([0]*512,kv_slots=range(3,515))
                key="kv.k"
                base=model.s.objects[key][1].base
                self.assertEqual(model.s.visible[key],[(base+3*2048,base+515*2048)])
                with self.assertRaises(Unsupported):
                    d.forward([2],kv_slots=[3])
                for slot in (1,0,2):
                    d.forward([2],kv_slots=[slot])
                    self.assertEqual(model.order[-1],slot+3)
                    self.assertEqual(len(model.order),515+model.next_step-1)
                self.assertEqual(model.s.visible[key],[(base,base+515*2048)])

    def test_invalid_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.json"
            path.write_text('{"L0.kv":"local","L0.kv":"direct"}')
            with self.assertRaises(Unsupported):
                read_placement(path)
        s=Session("direct")
        s.allocate("a",8,source=True,external=True,route="direct")
        s.allocate("b",8,source=True,external=True,route="staged")
        with self.assertRaises(Unsupported):
            s.allocate("a2",8,source=True,external=True,route="direct")

    @unittest.skipUnless(os.getenv("V5_WORKER"),"requires a worker")
    def test_incremental_matches_static(self):
        # This small experiment uses real SDK transactions, both paths at
        # once and a read of the previous step's stored output.
        class Fixture:
            tokens=512
            layers=1
            limit=2
            prefix=0
            placement={"D":"direct","S":"staged"}
            claimed=failed=False
            next_step=0
            def __init__(self):
                s=self.session=Session("direct",capacity=4096)
                self.d=s.allocate("D",2048,source=True,external=True)
                self.b=s.allocate("S",2048,source=True,external=True,route="staged")
                self.y=[s.allocate("out"+str(i),2048) for i in range(3)]
            def step(self,ids,send,*,kv_slots=None):
                self.current_slots=[self.next_step]
                i=self.next_step
                self.ids=ids
                s=self.session
                transfer(s,str(i),[self.d,self.b,self.y[0]][i],self.y[i],
                         np.arange(2048),np.arange(2048))
                s.launches[-1][0]["kind"]="KERNEL"
                if send:
                    send(s,"one")
                    s.launches.clear()
                self.next_step+=1
        worker=os.environ["V5_WORKER"]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            f=Fixture()
            for _ in range(3):
                f.step([],None)
            ref=f.session.run(worker,path/"static",logged=1)
            self.assertEqual([r["hbf_submitted"] for r in ref],[1,1,0])
            self.assertEqual(ref[0]["lhb_read_B"],4096)
            self.assertEqual(ref[1]["replica_write_B"],4096)
            f=Fixture()
            with DeviceSession(f,path/"live",worker,logged=1,arena_bytes=f.session.arena+4096) as d:
                with self.assertRaises(Unsupported):
                    DeviceSession(f,path/"wrong",worker)
                for i in range(3):
                    r=d.forward([i])
                    self.assertEqual(d.rows[0],ref[i])
                    self.assertEqual(r["physical_hbm_read_B"],ref[i]["hbm_read_B"]+ref[i]["replica_read_B"])
                    self.assertEqual(r["physical_hbm_write_B"],ref[i]["hbm_write_B"]+ref[i]["replica_write_B"])
                    self.assertEqual(r["end_fs"],d.clock)
                    self.assertEqual(r["finish_fs"],r["start_fs"]+ref[i]["elapsed_fs"])
                    self.assertEqual(r["drained_fs"],d.clock)
            with self.assertRaises(Unsupported):
                d.forward([77])
            for file in ("timeline.csv","summary.csv","events.csv"):
                self.assertEqual((path/"static"/file).read_bytes(),(path/"live"/file).read_bytes())

    @unittest.skipUnless(all(os.getenv(k) for k in ("V5_OUT","V5_A100","V5_PLANS")),
                         "requires captured kernels")
    def test_request(self):
        args=[Path(os.environ["V5_A100"]),Path(os.environ["V5_OUT"])/"compiler",
              Path(os.environ["V5_PLANS"]),512,1,3]
        for placement in ({"L1.oproj":"direct"},{"L0.kv":"staged"},{"embedding":"bad"}):
            with self.assertRaises(Unsupported):
                Forward(*args,placement=placement)
        model=Forward(*args,prefix=17,placement={"L0.qkv":"direct","L0.kv":"staged"})
        with tempfile.TemporaryDirectory() as tmp:
            with DeviceSession(model,Path(tmp)/"plan",None) as d:
                for bad in [[42],[VOCAB]*512,[-1]*512]:
                    with self.assertRaises(Unsupported):
                        d.forward(bad)
                for i in range(4):
                    info=d.forward([78]*512 if not i else [i])
                    self.assertEqual(info["operations"],25 if i else 34)
                    self.assertEqual(info["kernels"],24 if i else 31)
                    self.assertEqual(info["context"],529+i)
                    by={m["role"]:m["views"] for m in d.meta}
                    self.assertEqual(by["embedding"]["Y"],by["norm1"]["X"])
                    self.assertEqual(by["final_norm"]["X"],by["down"]["C"])
                    self.assertEqual(by["final_norm"]["R"],by["norm2"]["S"])
                    self.assertEqual(by["logits"]["C"],by["logit_cast"]["X"])
                    self.assertEqual(by["logit_cast"]["Y"][2],4*VOCAB)
                    k=by["kv_store"]["KB"]
                    self.assertEqual(model.s.visible[k[0]],[(k[1],k[1]+2048*(512+i))])
                    if i:
                        att=by["decode_attention_tiles"]
                        self.assertEqual(att["K_Buffer_live"][:2],k[:2])
                        self.assertEqual(att["K_Buffer_live"][2],(512+i)*2048)
                        self.assertEqual(att["K_Buffer_prefix"][2],17*2048)
                with self.assertRaises(Unsupported):
                    d.forward([1])

if __name__=="__main__":
    unittest.main()
