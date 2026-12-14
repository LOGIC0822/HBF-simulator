"""Check early writeback independently of the replacement policy."""
import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_session import RES, access
from v5ir.session import ReplayPolicy, Session

# Adjacent entries in this sparse allocation have the same home set.
STRIDE = (1600 << 20) // 2


def fixture(ops, policy=ReplayPolicy()):
    s = Session(policy=policy)
    buf = s.allocate("x", 1+max(max(ix) for _,ix in ops))
    for i, (kind, indices) in enumerate(ops):
        e = access(0,kind,"X",buf,indices)
        s.events(f"k{i}",dict(X=(buf,2)),RES,[[e]],{})
    return s


@unittest.skipUnless(os.getenv("V5_WORKER"),"requires v5 worker")
class EarlyCleaning(unittest.TestCase):
    def replay(self,ops,ways):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(ops).export(d/"plan.txt")
            subprocess.run([os.environ["V5_WORKER"],"--dirty-ways",str(ways),"--audit-writes"],
                           cwd=d,check=True,capture_output=True)
            def read(name):
                with (d/name).open() as f:
                    return [{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)]
            return read("summary.csv"),read("write_ledger.csv")

    def test_partial_clean_hit_redirty_and_other_set(self):
        # Two dirty sectors in line A. A different set has its own budget.
        # The second store to A does not refresh its first-dirty order.
        ops=[("STORE",[0,16]),("STORE",[STRIDE]),("STORE",[64]),("STORE",[1]),
             ("STORE",[2*STRIDE]),("LOAD",[0,1,16]),("STORE",[2])]
        r,led=self.replay(ops,2)
        self.assertEqual([x["l2_early_writeback_B"] for x in r],[0,0,0,0,64,0,32])
        self.assertEqual(r[4]["l2_resident_B"],5*32)
        self.assertEqual(r[4]["l2_dirty_B"],3*32)
        self.assertEqual(r[5]["hit_B"],6)
        self.assertEqual(r[5]["hbm_read_B"],0)
        self.assertEqual(r[6]["l2_new_dirty_B"],32)
        self.assertEqual([(x["pass"],x["first_dirty_pass"],x["dirty_payload_B"])
                          for x in led if x["writeback_B"]],[(4,0,6),(6,1,2)])

    def test_no_double_payment_when_cleaned_line_leaves(self):
        r,led=self.replay([("STORE",[i*STRIDE]) for i in range(18)],8)
        self.assertEqual([x["hbm_write_B"] for x in r],[0]*8+[32]*10)
        self.assertEqual(r[-1]["l2_dirty_B"],8*32)
        self.assertEqual(r[-1]["l2_resident_B"],16*32)
        self.assertEqual(sum(x["writeback_B"] for x in led),10*32)

    def test_invalid_limit_and_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i,(mode,n) in enumerate([("writeback","-1"),("writeback","16"),
                                         ("writeback","2.5"),("through","8")]):
                d=Path(tmp)/str(i)
                d.mkdir()
                fixture([("STORE",[0])],ReplayPolicy(store_policy=mode)).export(d/"plan.txt")
                p=subprocess.run([os.environ["V5_WORKER"],"--dirty-ways",n],cwd=d,capture_output=True)
                self.assertNotEqual(p.returncode,0)
                self.assertIn(b"dirty ways" if mode=="writeback" else b"sector writeback",p.stderr)

