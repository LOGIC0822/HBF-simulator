"""Strict reader for the structured TTIR subset found in the SM80 samples.

The original SSA names are local to a region. Arithmetic on address/index values
is evaluated during binding. Floating point dataflow is lowered to work, not run.
"""
import json
from pathlib import Path
import re

from .ir import Unsupported, digest, kernel, op, require, walk

REF = r"%([\w.-]+(?:#\d+)?)"
INT = {"addi": "add", "subi": "sub", "muli": "mul", "divsi": "div", "minsi": "min",
       "andi": "and", "cmpi": "cmp", "extsi": "cast"}
FP = {"addf": "add", "subf": "sub", "mulf": "mul", "divf": "div", "maxnumf": "max",
      "cmpf": "cmp", "truncf": "cast", "extf": "cast", "sitofp": "cast", "select": "select"}
TILE = {"tt.load": "LOAD", "tt.store": "STORE", "tt.dot": "MATMUL"}


def shape(text):
    return [int(x) for x in re.findall(r"(\d+)x", text.split("tensor<")[-1])]


def refs(text):
    return re.findall(REF, text)


def pattern(regex, line):
    m = re.search(regex, line)
    if not m:
        raise Unsupported(f"unrecognized syntax: {line[:140]}")
    return m.groups()


def simple(inst, out, ln):
    tag = inst.split()[0]
    args = refs(inst)
    ty = inst.rsplit(" : ", 1)[-1].split(" -> ")[-1].split(" to ")[-1]
    dims = shape(ty) if ty.startswith("tensor") else []
    dtype = re.findall(r"\b(?:bf16|f\d+|i\d+)\b|(?<=x)(?:bf16|f\d+|i\d+)", ty)
    attrs = dict(line=ln, shape=dims, dtype=dtype[-1] if dtype else "")
    if tag in TILE:
        if tag == "tt.load":
            attrs["cache"] = next(iter(re.findall(r"cacheModifier = (\w+)", inst)), "default")
        return op(TILE[tag], out, args, **attrs)
    if tag == "scf.yield":
        return op("YIELD", args=args, line=ln)
    if tag == "tt.get_program_id":
        fn = "pid"
        attrs["axis"] = "xyz".index(inst.split()[1])
    elif tag == "tt.make_range":
        fn = "range"
        for key in ("start", "end"):
            attrs[key] = int(pattern(key + r" = (-?\d+)", inst)[0])
    elif tag == "arith.constant":
        fn = "literal"
        val = inst.split()[1].removeprefix("dense<").removesuffix(">")
        if val.startswith("0x"):
            require(val == "0xFF800000", f"hex literal {val}")
            val = "-inf"
        elif attrs["dtype"].startswith("i"):
            val = int(val)
        else:
            val = float(val)
        attrs["value"] = val
    elif tag in ("tt.splat", "tt.broadcast"):
        fn = "broadcast"
    elif tag == "tt.expand_dims":
        fn = "expand"
        attrs["axis"] = int(pattern(r"axis = (\d+)", inst)[0])
    elif tag == "tt.addptr":
        fn = "addptr"
    elif tag.startswith("arith.") and tag[6:] in INT:
        fn = INT[tag[6:]]
        if fn == "cmp":
            attrs["pred"] = inst.split()[1].rstrip(",")
            require(attrs["pred"] in ("slt", "sge", "sgt", "sle", "eq", "ne"), "comparison")
    elif tag.startswith("arith.") and tag[6:] in FP:
        fn = FP[tag[6:]]
        if fn == "cmp":
            attrs["pred"] = inst.split()[1].rstrip(",")
        if fn == "select":
            require("f" in ty.split(",")[-1], "integer select not implemented")
        return op("ELEMENTWISE", out, args, fn=fn, **attrs)
    elif tag in ("math.exp", "math.log", "math.rsqrt"):
        return op("ELEMENTWISE", out, args, fn=tag[5:], **attrs)
    else:
        raise Unsupported(f"line {ln}: {tag}")
    return op("EXPR", out, args, fn=fn, **attrs)


def parse(text):
    lines = [(i, x.strip().split(" loc(")[0]) for i, x in enumerate(text.splitlines(), 1)
             if x.strip() and not x.strip().startswith(("#", "//"))]
    # Parameter locations contain nested parentheses, read them from the original line.
    headers = [x.strip() for x in text.splitlines() if "tt.func " in x]
    require(len(headers) == 1, "expected one public function")
    name, = pattern(r"tt.func public @(\w+)\(", headers[0])
    params = {}
    for var, ty, mod in re.findall(r"%([\w.-]+): (!tt\.ptr<\w+>|i32|i64|f32)([^,)]*)", headers[0]):
        p = dict(dtype=ty.removeprefix("!tt.ptr<").rstrip(">"), pointer=ty.startswith("!"))
        div = re.search(r"tt.divisibility = (\d+)", mod)
        if div:
            p["divisible"] = int(div[1])
        params[var] = p
    require(len(params) == headers[0].count("%"), "unhandled signature")
    pos = next(i for i, (_, x) in enumerate(lines) if x.startswith("tt.func ")) + 1

    def region():
        nonlocal pos
        body = []
        while pos < len(lines):
            ln, s = lines[pos]
            pos += 1
            if s.startswith("}"):
                require(s in ("}", "} else {") or re.fullmatch(r"} \{tt.num_stages = \d+ : i32}",s), s)
                return body, s
            if s.startswith("cf.cond_br"):
                cond, yes, no = pattern(r"cf.cond_br %(\w+), \^(\w+), \^(\w+)$", s)
                a, b, c = [x[1] for x in lines[pos:pos+3]]
                require(a.startswith("^"+yes+":") and b == "tt.return" and
                        c.startswith("^"+no+":"), "unsupported branch")
                body.append(op("GUARD", args=[cond], line=ln))
                pos += 3
                continue
            if s == "tt.return":
                require(lines[pos][1] == "}", "early return not recognized")
                continue
            out = []
            if s.startswith("%"):
                target, s = s.split(" = ", 1)
                sym, _, count = target[1:].partition(":")
                out = [f"{sym}#{i}" for i in range(int(count))] if count else [sym]
            if s.startswith("scf.for "):
                iv, lo, hi, step, state = pattern(
                    r"scf.for %(\w+) = %([\w.-]+) to %([\w.-]+) step %([\w.-]+) iter_args\((.*?)\)", s)
                pairs = re.findall(r"%(\w+) = %([\w.#-]+)", state)
                loop, tail = region()
                require(tail != "} else {", "loop terminator")
                n = op("LOOP", out, [lo,hi,step]+[b for a,b in pairs],
                       iv=iv, state=[a for a,b in pairs], body=loop, line=ln)
            elif s.startswith("scf.if "):
                branch, end = region()
                n = op("IF", out, refs(s), body=branch, line=ln)
                if end == "} else {":
                    n["otherwise"], end = region()
                require(end == "}", "bad if terminator")
            elif s.startswith('"tt.reduce"'):
                block = [x[1] for x in lines[pos:pos+4]]
                require(len(block) == 4 and block[0].startswith("^bb") and
                        block[2].startswith("tt.reduce.return") and block[3].startswith("})"),
                        "unsupported reducer")
                fn, = pattern(r" = arith\.(addf|maxnumf) ", block[1])
                pos += 4
                n = op("REDUCE", out, refs(s), line=ln, fn="sum" if fn == "addf" else "max",
                       axis=int(pattern(r"axis = (\d+)", s)[0]))
            else:
                n = simple(s, out, ln)
            body.append(n)
        raise Unsupported("unterminated region")

    body, end = region()
    require(end == "}" and [s for _,s in lines[pos:]] == ["}"], "unexpected module tail")
    return name, params, body


def pipeline(gpu, body):
    # Only accept a paired ring with a proven capacity and a matching wait/drain.
    # The compiler's requested num_stages does not establish buffer capacity.
    allocs = re.findall(r"ttg.local_alloc : \(\) -> !ttg.memdesc<(\d+)x(\d+)x(\d+)x\w+,", gpu)
    waits = [int(x) for x in re.findall(r"ttg.async_wait .*?num = (\d+)", gpu)]
    copies = gpu.count("ttg.async_copy_global_to_local ")
    loops = [n for n in walk(body) if n["kind"] == "LOOP"]
    if copies:
        require(len(loops) == 1 and len(allocs) == 2 and len(set(a[0] for a in allocs)) == 1,
                "unresolved ring layout")
        slots = int(allocs[0][0])
        loads = [x for x in loops[0]["body"] if x["kind"] == "LOAD" and len(x["shape"]) == 2]
        require(gpu.count("ttg.local_load ") >= 2 and gpu.count("ttg.memdesc_index ") >= 2
                and re.search(r"ttg\.async_wait %[^,]+, %\w+ \{num",gpu),
                "no paired wait or consumption")
        require(sorted([int(m),int(k)] for _,m,k in allocs) == sorted(n["shape"] for n in loads)
                and waits == [2*(slots-1),0] and copies == 2*(slots+1)
                and gpu.count("ttg.async_commit_group ") == copies, "unresolved async pipeline")
        loops[0].update(slots=slots, staged=[n["out"][0] for n in loads],
                        release="last_consumer", wait_group=True)
    else:
        require(not waits and not re.search(r"ttg\.async_|ttg\.barrier|gpu\.barrier", gpu),
                "unmodeled synchronization")
    return dict(copies=copies, allocations=allocs, wait_counts=waits,
                policy="consumer completion bounds slot reuse; not an instruction schedule")


def annotate_local_tiles(gpu, body):
    """Bind BF16 dot operands only when one SM80 layout explains the TTGIR.

    Each warp along M needs a copy of B, and each warp along N needs A.
    A register layout conversion is not a shared-memory read.
    """
    dots=[n for n in walk(body) if n["kind"]=="MATMUL"]
    layout=re.findall(r'^#mma = #ttg\.nvidia_mma<\{versionMajor = 2, .*?warpsPerCTA = \[(\d+), (\d+)\]',gpu,re.M)
    if not dots or len(layout)!=1:
        return
    wm,wn=map(int,layout[0])
    lines=re.findall(r"= tt\.dot (%[\w.]+), (%[\w.]+), (.*)",gpu)
    reads=set(re.findall(r"(%[\w.]+) = ttg\.local_load ",gpu))
    if len(lines)!=len(dots) or not reads:
        return
    dims=[re.findall(r"tensor<(\d+)x(\d+)xbf16, #ttg\.dot_op<",text) for _,_,text in lines]
    if not all(len(pair)==2 and text.count("parent = #mma,")==2 for pair,(_,_,text) in zip(dims,lines)):
        return
    for n,(a,b,_),pair in zip(dots,lines,dims):
        n["local_tile"]=dict(warps=[wm,wn],read=[a in reads,b in reads],
                             shapes=[list(map(int,dim)) for dim in pair])
    for n in walk(body):
        if n["kind"]=="REDUCE" and n["axis"]==1:
            n["row_warps"]=wn


def convert(path):
    p = Path(path)
    ttir, gpu, meta = [p.with_suffix(e).read_text() for e in (".ttir",".ttgir",".json")]
    name, params, body = parse(ttir)
    cfg = json.loads(meta)
    require(cfg["name"] == name and f"@{name}(" in gpu, "artifact mismatch")
    require(cfg.get("arch") == "sm80" or (isinstance(cfg["target"], dict) and cfg["target"]["arch"] == 80), "unsupported target")
    info = pipeline(gpu, body)
    annotate_local_tiles(gpu,body)
    return kernel(name, params, body, source=dict(
        hashes={k:digest(x.encode()) for k,x in zip(("ttir","ttgir","metadata"),(ttir,gpu,meta))},
        producer="triton", structure="TTIR", pipeline="TTGIR", addresses="runtime",
        version=cfg.get("triton_version"), async_evidence=info),
        resources={k:cfg.get(k) for k in ("num_warps","num_stages","shared","target")},
        origin="automatic")
