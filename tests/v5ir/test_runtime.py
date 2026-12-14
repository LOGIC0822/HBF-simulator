"""Worker-format contracts using the same synthetic plan as the IR tests."""
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_tile_plan as fixture
from v5ir.ir import Unsupported
from v5ir.runtime import GPU, HARDWARE, compile_plan, export, memory_profile, run_many


class RuntimeBridge(unittest.TestCase):
    def setUp(self):
        base = fixture.TileSemantics()
        base.setUp()
        self.plan = base.plan

    def test_one_graph_three_routes(self):
        payloads = set()
        for route in ("local", "direct", "staged"):
            compiled = compile_plan(self.plan,route,0)
            graph, buf, ev, offsets = compiled
            self.assertEqual(buf["B"].base,0)
            self.assertEqual(buf["B"].placement,route)
            self.assertGreaterEqual(buf["A"].base,2*buf["B"].count)
            self.assertGreaterEqual(buf["C"].base,buf["A"].base+2*buf["A"].count)
            self.assertEqual(offsets,[(0,0,0)])
            dest = io.StringIO()
            slots = export(dest,compiled,json.loads(HARDWARE.read_text()),GPU(),route,4096,1,1)
            self.assertEqual(slots,1)
            payloads.add(dest.getvalue().split("\n",1)[1])
        self.assertEqual(len(payloads),1)

    def test_plan_isolation(self):
        def simulate(plan, worker, out, *, repeats):
            out.mkdir()
            return [{"pass": i} for i in range(repeats)]

        with TemporaryDirectory() as name, patch("v5ir.runtime.run", simulate):
            root = Path(name)
            plan = root/"gemm.json"
            plan.touch()
            with self.assertRaises(Unsupported):
                run_many([plan], plan, root/"invalid", jobs=0)
            batch = run_many([plan, plan], plan, root/"out", jobs=4, repeats=2)
            self.assertEqual(json.loads((root/"out"/"batch.json").read_text()), batch)
            self.assertEqual(batch["jobs"], 2)
            self.assertEqual([x["directory"] for x in batch["runs"]], ["000-gemm", "001-gemm"])
            self.assertTrue(all(x["rows"] == [{"pass": 0}, {"pass": 1}] for x in batch["runs"]))
            with self.assertRaises(FileExistsError):
                run_many([plan], plan, root/"out", jobs=1, repeats=1)

    def test_invalid_binding(self):
        with self.assertRaises(Unsupported):
            compile_plan(self.plan,"local",2)
        with self.assertRaises(Unsupported):
            compile_plan(self.plan,"unknown",1)
        self.plan["shape"][2] += 64
        with self.assertRaises(Unsupported):
            compile_plan(self.plan,"direct",0)

    def test_memory_profile(self):
        compiled = compile_plan(self.plan,"local",0)
        hw = memory_profile()
        out = io.StringIO()
        export(out,compiled,hw,GPU(),"local",4096,1,1)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0].split()[0],"v5-worker-2")
        self.assertEqual(lines[5].split()[3:],["64","16","64"])
        self.assertEqual(lines[7].split()[-2:],["xor","4096"])
        self.assertEqual(lines[8].split()[-1],"876")
        self.assertEqual(json.loads(HARDWARE.read_text())["gpu_return"]["max_in_flight"],876)
        legacy = HARDWARE.parents[1]/"v4/hardware.json"
        self.assertEqual(json.loads(legacy.read_text())["gpu_return"]["max_in_flight"],128)
        for groups,cap in ((3,4096),(8,96)):
            hw["hbm"]["groups"]=groups
            hw["l2"]["fill_bytes_per_slice"]=cap
            with self.assertRaises(Unsupported):
                export(io.StringIO(),compiled,hw,GPU(),"local",4096,1,1)

    def test_resource_limits(self):
        compiled = compile_plan(self.plan,"direct",1)
        hw = json.loads(HARDWARE.read_text())
        for gpu,cap in ((GPU(regs=128),4096),(GPU(shared_B=128),4096),(GPU(),512)):
            with self.assertRaises(Unsupported):
                export(io.StringIO(),compiled,hw,gpu,"direct",cap,1,1)
        hw["l2"]["slices"] = 40
        with self.assertRaises(Unsupported):
            export(io.StringIO(),compiled,hw,GPU(),"direct",4096,1,1)
