"""Held-out inputs, without editing or fitting the converter. Run from the v5 worktree."""
import hashlib
from pathlib import Path
import json
from dataclasses import replace
import sys
import numpy as np

from v5ir.ir import require, fingerprint
from v5ir.checker import Bound, replay
from v5ir.program import serial_check
from cases import compiled, attention, verify, rows, check_prefill, check_split, check_reduce
from validate_frontend import check_matrix, pids, on_time

out, archive = map(Path,sys.argv[1:3])
for line in (out/"frozen-frontend.sha256").read_text().splitlines():
    sha,path = line.split()
    require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,"frontend changed")
root = out/"holdout"
report = []
for sample in json.loads((root/"inputs.json").read_text()):
    b = compiled(root,sample)
    count = 0
    for p in pids(b.grid):
        if len(sample["dims"])==6:
            ev = check_matrix(b,p,sample["dims"])
        else:
            m,n = sample["dims"]
            ev = b.expand(p)
            for name in ("X","Y","W"):
                verify(ev,name,np.arange(n)+(p[0]*n if name!="W" else 0))
            require(sum(e.kind=="REDUCE" for e in ev)==1,"RMSNorm reduction")
        replay(ev,on_time)
        count += 1
    report.append(dict(case=sample["name"],shape=sample["dims"],ctas=count,ir=fingerprint(b.doc)))

rng = np.random.default_rng(61793)
for pre,length,splits,prefix in [(True,395,1,159),(False,711,5,0)]:
    names = ["_fwd_kernel"] if pre else ["_fwd_grouped_kernel_stage1","_fwd_kernel_stage2"]
    permutation = rng.permutation(prefix if pre else length)
    launches = []
    for nm in names:
        b = attention(archive/"t2048",nm,length,splits,prefix)
        indices = replace(b.bind["kv_indices"],data=permutation.tolist())
        variant = Bound(b.doc,b.grid,dict(b.bind,kv_indices=indices))
        checked = []
        for p in pids(b.grid):
            base = b.expand(p)
            es = variant.expand(p)
            if pre:
                check_prefill(base,p,length,prefix,False)
            elif nm.endswith("1"):
                check_split(base,p,length,splits,False)
            else:
                check_reduce(base,p,length,splits)
            require(len(base)==len(es),"unexpected control divergence")
            for before,after in zip(base,es):
                require(before.kind==after.kind and before.deps==after.deps and
                        before.tensor==after.tensor and before.work==after.work,"structure changed")
                if before.tensor in ("K_Buffer","V_Buffer"):
                    t = before.offsets//1024
                    expected = permutation[t]*1024+before.offsets%1024
                    require(np.array_equal(after.offsets,expected),"indirect sequence")
                elif before.tensor:
                    require(np.array_equal(before.offsets,after.offsets),"unrelated address")
            replay(es,on_time)
            checked.append(es)
        launches.append((nm,checked,{"partial","lse"}))
        report.append(dict(case=nm,shape=[length,splits,prefix],ctas=len(checked),ir=fingerprint(b.doc)))
    if not pre:
        events = serial_check(launches,on_time)
        require(events[0]["published"]==events[1]["consumed"]>0,"intermediate coverage")
destination = Path(sys.argv[3]) if len(sys.argv)>3 else root/"checked.json"
destination.write_text(json.dumps(report,indent=2)+"\n")
print(len(report),"held-out kernel bindings checked,",sum(r["ctas"] for r in report),"CTAs")
