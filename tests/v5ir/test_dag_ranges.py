"""Compare DAG cache representation to the ordinary sector path including exact event times."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_session_ranges import session


@unittest.skipUnless(os.getenv("V5_WORKER"), "set V5_WORKER to test DAG weight passes")
class GraphRanges(unittest.TestCase):
    def replay(self, steps, deps, reference):
        # A view alias blocks single-use optimization without inserting a load.
        lines=session(["cold"],False).splitlines()
        header=["v5-worker-7 local 1 32","0 139264 0 0 928 4096 16 18 24 33 2 128 30 1 0 0",
                *lines[2:11],"0 139264 33685504"]
        plan=["1 0",f"0 {len(steps)}","2 64 65536 131072"]
        plan += [" ".join(map(str,[0,len(xs),*xs])) for xs in deps]
        plan += ["1 256 131072" if step=="tail" else "1 256 0" for step in steps]
        for i,step in enumerate(steps):
            kernel=session([step],reference).splitlines()[11:]
            kernel[0]=f"k{i} "+kernel[0].split(" ",1)[1]
            # Concurrent GEMMs read the same weights but own different outputs.
            if i%2:
                kernel=[x.replace("131072","135168") for x in kernel]
            plan.extend(kernel)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"plan.txt").write_text("\n".join(header)+"\n")
            child=subprocess.run([os.environ["V5_WORKER"],"--stream","--parallel","--dirty-ways","8"],
                cwd=path,input="\n".join(plan+["0",""]),text=True,capture_output=True,timeout=30)
            self.assertEqual(child.returncode,0,child.stderr)
            stats=dict(v.split("=") for v in child.stdout.strip().splitlines()[-1].split())
            result={name:(path/name).read_bytes() for name in (
                "events.csv","timeline.csv","summary.csv","kernels.csv","capacity.csv")}
            return result,{k:int(v) for k,v in stats.items()}

    def compare(self, steps, deps):
        ref,regular=self.replay(steps,deps,True)
        got,stats=self.replay(steps,deps,False)
        self.assertEqual(regular["single_use_rows"],0)
        for name in ref:
            self.assertEqual(ref[name],got[name],name)
        return stats

    def test_fork_observes_earlier_partial_weights(self):
        stats=self.compare(["half","tail","tail","cold"],[[],[0],[0],[1,2]])
        self.assertEqual(stats["single_use_rows"],256)
        self.assertGreater(stats["restored_sectors"],0)

    def test_shared_concurrent_readers_keep_sector_merges(self):
        stats=self.compare(["cold","cold"],[[],[]])
        self.assertEqual(stats["single_use_rows"],0)
        self.assertEqual(stats["shared_rows"],0)

    def test_exclusive_after_join_and_warm_reuse(self):
        stats=self.compare(["tail","tail","cold","cold"],[[],[],[0,1],[2]])
        self.assertEqual(stats["single_use_rows"],0)

    def test_transitive_chain_restores_warm_lines(self):
        stats=self.compare(["cold","tail","cold"],[[],[0],[1]])
        self.assertEqual(stats["single_use_rows"],256)
        self.assertGreater(stats["restored_sectors"],0)
