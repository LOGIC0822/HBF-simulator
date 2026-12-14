"""Cross-launch L2 state and backpressure under the v5 session protocol."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from verify_memory_speed import workload


def session(steps, reference):
    # An unused alias of each read region forces ordinary sector execution.
    # It changes neither the active memory instructions nor hardware settings.
    args = workload("local").splitlines()
    text = [f"v5-worker-4 local {len(steps)} 32",
            "0 135168 0 928 4096 16 18 24 33 2 128 30", *args[4:13]]
    for i, step in enumerate(steps):
        if step == "store":
            # A later kernel writes part of an input after a full-line pass.
            text.extend([f"update{i} variable 1 1", "X 65536 4096 2 1",
                         "1 1 1", "0 0 0", "0 STORE X 0 0 0 1", "65568 32 1 0"])
            continue
        if step == "tail":
            # Read a different sector of a line which used to share one mask.
            text.extend([f"tail{i} variable 1 1", "X 64 32 1 0",
                         "1 1 1", "0 0 0", "0 LOAD X 0 0 0 1", "64 32 1 0"])
            continue
        opts = dict(shared=step == "reuse", row=64 if step == "half" else 128)
        body = workload("local", **opts).splitlines()[13:]
        if step == "partial":
            body = ["65536 32 1 0" if x == "65536 128 1 0" else x for x in body]
        views = ["A 65536 4096 2 1", "B 0 65536 1 0", "C 131072 4096 3 1"]
        if reference:
            views += ["X 0 65536 1 0", "Y 65536 4096 2 1"]
        text += [f"gemm{i} regular 2 {len(views)}", *views, *body]
    return "\n".join(text) + "\n"


@unittest.skipUnless(os.environ.get("V5_WORKER"), "set V5_WORKER to test cache passes")
class SessionRanges(unittest.TestCase):
    def compare(self, *steps, writeback=False):
        worker = Path(os.environ["V5_WORKER"]).resolve(strict=True)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for ref in [True, False]:
                d = Path(tmp) / str(ref)
                paths.append(d)
                d.mkdir()
                text=session(steps,ref)
                if writeback:
                    lines=text.splitlines()
                    lines[0]=lines[0].replace("worker-4","worker-6")
                    fields=lines[1].split()
                    lines[1]=" ".join([*fields[:2],"0",*fields[2:],"1","0","0"])
                    text="\n".join(lines)+"\n"
                (d / "plan.txt").write_text(text)
                run = subprocess.run([worker], cwd=d, text=True, capture_output=True, timeout=20)
                self.assertEqual(run.returncode, 0, run.stderr)
                stats = dict(item.split("=") for item in
                             run.stdout.strip().splitlines()[-1].split())
                if ref:
                    self.assertEqual(int(stats["single_use_rows"]) + int(stats["shared_rows"]), 0)
            for name in ("summary.csv", "events.csv", "timeline.csv"):
                self.assertEqual(*[(d / name).read_bytes() for d in paths], name)
            return {k: int(v) for k, v in stats.items()}

    def test_cold_weights_can_bypass_unrelated_dirty_masks(self):
        got=self.compare("store", "cold", "cold", writeback=True)
        self.assertEqual(got["single_use_rows"],256)
        self.assertEqual(got["collapsed_rows"],0)

    def test_single_use_then_warm(self):
        got = self.compare("cold", "cold")
        self.assertEqual(got["single_use_rows"], 256)
        self.assertGreater(got["restored_sectors"], 0)
        self.assertGreater(got["collapsed_rows"], 0)

    def test_partial_warm_input_stays_uncompressed(self):
        got = self.compare("partial", "cold")
        self.assertEqual(got["collapsed_rows"], 0)

    def test_half_line_does_not_create_a_hit(self):
        got = self.compare("half", "tail")
        self.assertEqual(got["single_use_rows"], 256)

    def test_shared_read_then_partial_use(self):
        got = self.compare("reuse", "tail", "store", "partial")
        self.assertGreater(got["shared_rows"], 256)
        self.assertGreater(got["restored_sectors"], 0)


if __name__ == "__main__":
    unittest.main()
