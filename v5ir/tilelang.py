"""Convert a restricted TileLang PrimFunc via the exported TIR script AST.
No evaluation of user Python. Only full, contiguous, constant-size regions.
"""
import ast
import math

from .ir import Unsupported, digest, kernel, op, require
from .tiles import RegionBuilder


def call(x):
    if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute):
        return ast.unparse(x.func)
    return ""


def lit(x):
    return ast.literal_eval(x)


def convert(prim, version):
    return from_script(prim.script(), version)


def from_script(script, version):
    func, = ast.parse(script).body
    require(isinstance(func, ast.FunctionDef), "expected PrimFunc")
    dims, local, indices, values = {}, {}, {}, {}
    b = RegionBuilder()
    grid, block = [1]*3, [1]*3

    def index(x):
        if isinstance(x, ast.Name):
            return indices[x.id]
        if isinstance(x, ast.Constant):
            return b.const(lit(x))
        if isinstance(x, ast.BinOp) and isinstance(x.op,(ast.Mult,ast.Add)):
            return b.expr("mul" if isinstance(x.op, ast.Mult) else "add", index(x.left),index(x.right))
        raise Unsupported("non-affine region")

    def region(x):
        require(call(x) == "T.region" and len(x.args) == 4, "expected 2D region")
        view, _, m, n = x.args
        name = view.value.id
        size = [lit(m),lit(n)]
        starts = view.slice.elts
        if name in local:
            require(all(lit(s) == 0 for s in starts) and size == local[name], "partial local view")
            return name, size, None
        require(name in dims, "missing tensor")
        return name, size, b.view(name,dims[name],list(map(index,starts)),size)

    def lower(seq, in_loop=False):
        for stmt in seq:
            if isinstance(stmt, ast.Assign):
                x = stmt.value
                key = stmt.targets[0].id
                if call(x) == "T.match_buffer":
                    dims[key] = list(lit(x.args[1]))
                    stride = {k.arg:lit(k.value) for k in x.keywords}
                    require(len(dims[key]) == 2 and lit(x.args[2]) == "bfloat16" and
                            stride == {"strides":(dims[key][1],1)}, "tensor layout")
                elif call(x) == "T.sblock_alloc_buffer":
                    local[key] = list(lit(x.args[0]))
                else:
                    raise Unsupported(f"allocation at {stmt.lineno}")
            elif isinstance(stmt, ast.With):
                require(len(stmt.items)==1 and call(stmt.items[0].context_expr)=="T.sblock","scope")
                lower(stmt.body,in_loop)
            elif isinstance(stmt, ast.For):
                it = stmt.iter
                var = stmt.target.id
                if call(it) == "T.thread_binding":
                    axis = lit(it.keywords[0].value)
                    dim = "xyz".index(axis[-1])
                    if axis.startswith("blockIdx"):
                        indices[var] = b.expr("pid", axis=dim)
                        grid[dim] = lit(it.args[0])
                    else:
                        require(axis.startswith("threadIdx"), "axis")
                        block[dim] = lit(it.args[0])
                    lower(stmt.body)
                else:
                    require(call(it) == "T.serial" and len(it.args) == 1 and not in_loop, "loop")
                    stages = lit(it.keywords[0].value)["num_stages"] if it.keywords else 1
                    acc = list(values)
                    require(len(acc) == 1, "single accumulator required")
                    bounds = [b.const(i) for i in (0,lit(it.args[0]),1)]
                    state = [values[acc[0]]]
                    prefix,b.code = b.code,[]
                    indices[var] = "iv"
                    values[acc[0]] = "carry"
                    lower(stmt.body,True)
                    require(values[acc[0]] != "carry", "missing update")
                    b.code.append(op("YIELD",args=[values[acc[0]]]))
                    loop, b.code = b.code, prefix
                    values.clear()
                    values[acc[0]] = b.emit("LOOP",bounds+state,iv="iv",state=["carry"],
                                            body=loop,requested_stages=stages)
                    indices.pop(var)
            elif isinstance(stmt, ast.Expr):
                x = stmt.value
                name = call(x)
                if name in ("T.reads", "T.writes") and not x.args:
                    continue
                if name == "T.fill":
                    dst, size, _ = region(x.args[0])
                    require(dst in local and lit(x.args[1])==0, "initial value")
                    values[dst] = b.expr("literal",value=0.,shape=size)
                elif name == "T.copy":
                    require(len(x.args)==2 and not x.keywords, "copy modifiers")
                    src, size, read = region(x.args[0])
                    dst, target, write = region(x.args[1])
                    require(size == target and bool(read) != bool(write), "copy layout")
                    if read:
                        values[dst] = b.emit("LOAD",read,shape=size,target=dst,line=stmt.lineno)
                    else:
                        b.code.append(op("STORE",args=[write[0],values[src],write[1]],line=stmt.lineno))
                elif name == "T.gemm":
                    require(in_loop and all(ast.unparse(x.args[i])=="T.bool(False)" for i in (3,4,9)),
                            "unsupported GEMM transpose/clear")
                    a,w,c = [region(r)[0] for r in x.args[:3]]
                    values[c] = b.emit("MATMUL",[values[a],values[w],values[c]],
                                       shape=local[c],line=stmt.lineno)
                else:
                    raise Unsupported(f"call at {stmt.lineno}: {name}")
            else:
                raise Unsupported(f"statement at {stmt.lineno}")

    lower(func.body)
    require(math.prod(block)>0 and min(grid)>0, "launch")
    return kernel(func.name,b.params,b.code,resources=dict(grid=grid,block=block),
                  source=dict(producer="tilelang",version=version,script=digest(script.encode()),
                              pipeline="TIR stage annotation only; explicit slots unresolved"),
                  origin="automatic")
