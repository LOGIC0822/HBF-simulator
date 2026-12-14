"""Build a shape-specific IR bundle from actual SGLang dispatch and BF16 trace plans.

The resulting directory is used by run_v5_hisim.sh --batch-ir DIR. It contains
no recorded timings or sampled token IDs. Unsupported dispatch is rejected.
"""
import argparse
import json
from pathlib import Path
import shutil

from .attention import Capture, resources
from .ir import require
from .qwen_layer import plan_names
from .runtime import sha
from .tile_plan import validate

DIMS = dict(qkv=(6144,4096), oproj=(4096,4096), gate_up=(24576,4096),
            down=(4096,12288), logits=(151936,4096))

def decode_names(size):
    return {role:f"decode-b{size}-"+role for role in DIMS}


DECODE=decode_names(2)
SCHEMA="v5.batch/1"
def lengths_for(manifest):
    size,n=manifest["requests"],manifest["tokens"]
    lengths=manifest.get("lengths",[n]*size)
    require(len(lengths)==size and size in (2,3,4) and all(type(t) is int and t>0 for t in lengths)
            and max(lengths)==n and sum(lengths) in (512,1024,1536,2048),"unsupported captured batch")
    return lengths


def validate_dispatch(capture, plans, lengths):
    """Check every layer against the imported plan, including Split-K changes."""
    n=capture.tokens
    size=len(lengths)
    decode=decode_names(size)
    for phase in ("prefill","decode"):
        names=plan_names(sum(lengths),phase) if phase=="prefill" else decode
        m=sum(lengths) if phase=="prefill" else size
        nodes=capture.capture[phase][str(n)]["nodes"]
        for role,(cols,k) in DIMS.items():
            name=decode[role] if role=="logits" else names[role]
            plan=plans[name]
            validate(plan)
            require(plan["shape"]==[size if role=="logits" else m,cols,k],"batch GEMM shape mismatch")
            actual=[x for x in nodes if x["role"]==role]
            expected=[None] if role=="logits" else list(range(36))
            require([x["layer"] for x in actual]==expected and
                    all(x["kernel"]==plan["kernel"]["name"] and
                        resources(x)==plan["kernel"]["resources"] for x in actual),
                    f"unmatched batch GEMM dispatch: {phase} {role}")
        grids=({"prefill_attention":[size,32,(n+127)//128]} if phase=="prefill" else
               {"decode_attention_tiles":[size,8,8],"decode_attention_reduce":[size,32,1]})
        for role,grid in grids.items():
            for j in range(36):
                _,r=capture.triton(phase,role,j)
                require(r["grid"]==grid,"batch attention dispatch mismatch")


def build(archive, plans, narrow, out, tail=None, smaller=()):
    """narrow/{qkv,out,gate,down,logits}/plan.json comes from v5ir.import_trace."""
    files=list(archive.glob("t*/gpu/trace-attention/batches.jsonl"))
    require(len(files)==1,"provide one capture directory per batch shape")
    n=int(files[0].parents[2].name[1:])
    cap=Capture(archive,n)
    records=[json.loads(s) for s in (cap.root/"gpu/trace-attention/batches.jsonl").read_text().splitlines()]
    require(records and records[0]["phase"]=="P", "missing Prefill")
    meta=dict(schema=SCHEMA,requests=len(records[0]["seq"]),tokens=max(records[0]["seq"]))
    if min(records[0]["seq"])!=meta["tokens"]:
        meta["lengths"]=records[0]["seq"]
    lengths=lengths_for(meta)
    size=len(lengths)
    for frames in cap.capture.values():
        frames[str(meta["tokens"])]=frames.pop(str(n))
    n=cap.tokens=meta["tokens"]
    require({r["phase"] for r in records}=={"P","D"} and all(
        r["seq"]==[t+(r["step"] if r["phase"]=="D" else 0) for t in lengths] and
        len(r["ids"])==len(set(r["slots"]))==len(r["slots"])==(sum(lengths) if r["phase"]=="P" else size)
        for r in records), "invalid batch capture or unsupported shape")
    docs={name:json.loads((plans/(name+".json")).read_text()) for name in plan_names(sum(lengths),"prefill").values()}
    for role,key in decode_names(size).items():
        path=narrow/{"oproj":"out","gate_up":"gate"}.get(role,role)/"plan.json"
        docs[key]=json.loads(path.read_text())
    validate_dispatch(cap,docs,lengths)
    # The generic launch extractor labels this gather as infrastructure.
    # Only the gather between last-token index generation and logits is relabelled.
    for phase,frames in cap.capture.items():
        frame=frames[str(n)]
        nodes=frame["nodes"]
        if phase=="prefill":
            require(nodes[-4]["role"]=="logit_select_index" and nodes[-3]["kernel"]=="vectorized_gather_kernel"
                    and nodes[-2]["role"]=="logits" and nodes[-3]["grid"]==[size,2,1],"unknown last-token gather")
            nodes[-3]["role"]="logit_gather"
        frames[str(n)]={"nodes":nodes}
    out.mkdir(parents=True,exist_ok=False)
    (out/"plans").mkdir()
    for key,doc in docs.items():
        (out/"plans"/(key+".json")).write_text(json.dumps(doc,indent=2)+"\n")
    for tail in ([tail] if tail else [])+list(smaller):
        bs,nt=check_bundle(tail)
        require(nt==n and 2<=bs<size and not (out/f"b{bs}").exists(),"mismatched smaller batch")
        shutil.copytree(tail,out/f"b{bs}")
    target=out/f"t{n}"
    for symbol in cap.docs:
        src,=(cap.root/"gpu/triton").glob("*/"+symbol+".ttir")
        folder=target/"gpu/triton"/src.parent.name
        folder.mkdir(parents=True,exist_ok=True)
        for ext in (".ttir",".ttgir",".json",".cubin"):
            shutil.copyfile(src.with_suffix(ext),folder/(symbol+ext))
    (target/"captured.json").write_text(json.dumps(cap.capture)+"\n")
    files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out/"batch.json").write_text(json.dumps(dict(**meta,files=files),indent=2)+"\n")


def check_bundle(path):
    manifest=json.loads((path/"batch.json").read_text())
    size,n=manifest["requests"],manifest["tokens"]
    require(manifest["schema"]==SCHEMA
            and manifest["files"]=={str(p.relative_to(path)):sha(p) for p in sorted(path.rglob("*"))
                                   if p.is_file() and p!=path/"batch.json"},"changed batch IR bundle")
    plans={p.stem:json.loads(p.read_text()) for p in (path/"plans").glob("*.json")}
    validate_dispatch(Capture(path,n),plans,lengths_for(manifest))
    return size,n


def width_label(size):
    return "single" if size==1 else "captured-pair" if size==2 else "captured-batch"


def select_bundle(root,size,n,*,prompts=None):
    """Retirement may change Decode dispatch. Never infer it from another width."""
    root=Path(root)
    manifest=json.loads((root/"batch.json").read_text())
    if manifest["requests"]!=size:
        root=root/f"b{size}"
        require((root/"batch.json").is_file(),f"no captured batch for {size} active requests")
        manifest=json.loads((root/"batch.json").read_text())
    require((manifest["requests"],manifest["tokens"])==(size,n),"batch shape mismatch")
    if prompts is not None:
        require(sorted(prompts)==sorted(lengths_for(manifest)), "no matching Prefill launch for these requests")
    return root


def bundle_for_width(root, width):
    """Keep the exact batch-width specialization even for a derived row count."""
    root=Path(root)
    if json.loads((root/"batch.json").read_text())["requests"]!=width:
        root=root/f"b{width}"
    require((root/"batch.json").is_file() and
            json.loads((root/"batch.json").read_text())["requests"]==width,
            f"missing {width}-request launch bundle")
    return root


def validate_workload(root,specs,running,*,adaptive=False,chunk_size=0):
    size,n=check_bundle(root)
    lengths=lengths_for(json.loads((root/"batch.json").read_text()))
    continuous=len({x["arrival_ms"] for x in specs})>1
    if adaptive:
        require(2<=running<=size<=4 and all(type(x["tokens"]) is int and 0<x["tokens"]<=32768 for x in specs)
                and (0<chunk_size<=2048 or (chunk_size==0 and
                     sum(sorted((x["tokens"] for x in specs),reverse=True)[:running])<=2048)),
                "adaptive IR requires 2..4 active seats and <=2048 rows per dispatch")
        for width in range(2,running+1):
            sub=bundle_for_width(root,width)
            if sub!=root:
                check_bundle(sub)
        return True
    if continuous and size==running==2 and len(specs)>size:
        require(lengths==[n,n] and n in (512,1024,2048) and all(x["tokens"]==n for x in specs),
                "queued arrivals need matching single and pair plans")
        return True
    require(size==running and sorted(x["tokens"] for x in specs)==sorted(lengths),
            "request lengths do not match the selected batch IR")
    if continuous:
        # Admission is decided by hisim. Singleton Prefill must have a native
        # plan, and every possible active width needs a captured Decode.
        require(size==2 and all(t in (512,1024,2048) for t in lengths),
                "continuous mode requires two available standalone Prefill plans")
        return True
    # Only distinct completion times can change the number of active sequences.
    steps=[x["decode_steps"] for x in specs]
    for t in set(steps):
        count=sum(d>t for d in steps)
        if count>1:
            check_bundle(select_bundle(root,count,n))
    return False


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","plans","narrow","out"):
        parser.add_argument("--"+arg,required=True,type=Path)
    parser.add_argument("--tail",type=Path,help="Smaller captured batch used after requests retire")
    parser.add_argument("--smaller",type=Path,action="append",default=[],
                        help="Add a narrower captured width, e.g. B=3 when the main bundle is B=4")
    args=parser.parse_args()
    build(**vars(args))
    check_bundle(args.out)
