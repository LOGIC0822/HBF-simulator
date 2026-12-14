"""Regular 2D regions lowered to the same index and work operations as TTIR."""
from .ir import op, require, kernel


class RegionBuilder:
    def __init__(self):
        self.params = {}
        self.code = []
        self.count = 0

    def emit(self, kind, args=(), **attrs):
        self.count += 1
        result = f"t{self.count}"
        self.code.append(op(kind, result, args, **attrs))
        return result

    def expr(self, fn, *args, **attrs):
        return self.emit("EXPR", args, fn=fn, **attrs)

    def const(self, value):
        return self.expr("literal", value=value)

    def offset(self, index, stride):
        return self.expr("mul", index, self.const(stride))

    def view(self, name, dims, starts, extents, transpose=False):
        self.params[name] = dict(pointer=True, dtype="bf16", elements=dims[0]*dims[1])
        indices, masks = [], []
        for axis, (start, size, bound) in enumerate(zip(starts, extents, dims)):
            r = self.expr("range", start=0, end=size)
            x = self.expr("add", start, r)
            x = self.expr("expand", x, axis=axis if transpose else 1-axis)
            indices.append(x)
            masks.append(self.expr("cmp", x, self.const(bound), pred="slt"))
        offset = self.expr("add", self.offset(indices[0], dims[1]), indices[1])
        return self.expr("addptr", name, offset), self.expr("and", *masks)


def ampere_template(launch, m, n, k, *, order):
    """The caller must provide the CTA order. No Warp order is inferred."""
    import re
    name = launch["kernel"]
    match = re.fullmatch(r"ampere_bf16_s16816gemm_bf16_(256x128|128x256)_ldg8_f2f_stages_64x3_tn",name)
    require(match and min(m,n,k) > 0, "unmatched implementation")
    bn, bm = map(int, match[1].split("x"))
    grid = [(n+bn-1)//bn,(m+bm-1)//bm,1]
    require(launch["grid"] == grid and launch["block"] == [256,1,1],
            "launch mismatch or Split-K")
    require(order in ("grid","m_first"), "unknown CTA layout")
    return tn_kernel(launch,(m,n,k),(bm,bn,64),order,origin="template",
                     source=dict(producer="explicit template",tile="symbol and grid",layout="TN",
                                 assumptions=["one logical read per tile","no inferred async timing"],
                                 unresolved=["warp order","physical reloads","buffer release"]))


def coordinate(order, x, y, gx, gy, builder=None):
    """Evaluate the same mapping for a compact tile or emit it as SSA.

    Within a group, M advances first. Adjacent groups can reverse N.
    The last group may have fewer rows. A tile itself must still be full.
    """
    if order == "grid":
        return y,x
    if order == "grid_linear":
        if builder:
            return builder.const(0),builder.expr("add",builder.offset(y,gx),x)
        return 0,y*gx+x
    if order == "m_first":
        height,reverse = gy,False
    elif order == "serpentine":
        height,reverse = 1,True
    else:
        require(isinstance(order,dict) and set(order)=={"group_m","reverse_odd"},
                "unknown output mapping")
        height,reverse = order["group_m"],order["reverse_odd"]
        require(type(height) is int and 0 < height <= gy
                and type(reverse) is bool, "invalid row grouping")
    if not builder:
        group = y//height
        active = min(height,gy-group*height)
        col,row = divmod((y%height)*gx+x,active)
        return group*height+row, gx-1-col if reverse and group%2 else col
    b = builder
    group = b.expr("div",y,b.const(height))
    first = b.offset(group,height)
    local = b.expr("add",b.offset(b.expr("sub",y,first),gx),x)
    active = b.expr("min",b.const(height),b.expr("sub",b.const(gy),first))
    col = b.expr("div",local,active)
    row = b.expr("add",first,b.expr("sub",local,b.expr("mul",col,active)))
    if reverse:
        odd = b.expr("and",group,b.const(1))
        col = b.expr("select",odd,b.expr("sub",b.const(gx-1),col),col)
    return row,col


def infer_order(coords,gx,gy):
    """Choose a formula only after checking every observed output coordinate."""
    require(len(coords)==len(set(coords.values()))==gx*gy and
            all(0<=x<gx and 0<=y<gy and 0<=i<gy and 0<=j<gx
                for (x,y),(i,j) in coords.items()), "non-bijective output")
    def errors(rule):
        return sum(coordinate(rule,x,y,gx,gy)!=target for (x,y),target in coords.items())
    counts = {s:errors(s) for s in ("grid","m_first","serpentine")}
    # Equivalent formulas on a one-row grid have identical observable semantics.
    if not counts["grid"]:
        return "grid",counts
    for rule in ("m_first","serpentine"):
        if not counts[rule]:
            return rule,counts
    # Consecutive row IDs in the first column reveal the candidate height.
    # Do not extrapolate the first run until the remainder matches exactly.
    h = 0
    while h < gy and coords[h%gx,h//gx] == (h,0):
        h += 1
    if 1 < h < gy:
        for reverse in (False,True):
            rule = dict(group_m=h,reverse_odd=reverse)
            if errors(rule)==0:
                return rule,counts
    require(False,"unclassified CTA permutation")


def tn_kernel(launch, shape, tile, order, *, source, cuts=None, slices=1, origin="trace"):
    """Generate masked BF16 A @ B.T for any supported tile and partition layout.

    Each z covers an explicit K interval. Slices are within-CTA accumulator
    chains and must be reduced before the visible rows of C are published.
    """
    m,n,k = shape
    bm,bn,bk = tile[:3]
    gx,gy,gz = launch["grid"]
    require(slices in (1,2) and bk % slices == 0, "invalid K slices")
    require((cuts is None and gz == 1) or (cuts and len(cuts)==gz+1), "K bounds")
    b = RegionBuilder()
    x,y = b.expr("pid",axis=0), b.expr("pid",axis=1)
    y,x = coordinate(order,x,y,gx,gy,b)
    row,col = b.offset(y,bm),b.offset(x,bn)
    if gz > 1:
        z = b.expr("pid",axis=2)
        def select(values):
            v = b.const(values[-1]//bk)
            for i in reversed(range(gz-1)):
                eq = b.expr("cmp",z,b.const(i),pred="eq")
                v = b.expr("select",eq,b.const(values[i]//bk),v)
            return v
        lo,hi = select(cuts[:-1]),select(cuts[1:])
    else:
        lo,hi = b.const(0),b.const((k+bk-1)//bk)
    bounds = [lo,hi,b.const(1)]
    zero = b.expr("literal",value=0.,shape=[bm,bn])
    state = [f"acc{i}" for i in range(slices)]
    out = [f"sum{i}" for i in range(slices)]
    prefix,b.code = b.code,[]
    panel = b.offset("step",bk)
    products = []
    width = bk//slices
    for i in range(slices):
        start = b.expr("add",panel,b.const(width*i)) if i else panel
        a = b.emit("LOAD",b.view("A",(m,k),(row,start),(bm,width)),shape=[bm,width])
        w = b.emit("LOAD",b.view("B",(n,k),(col,start),(bn,width),True),shape=[width,bn])
        products.append(b.emit("MATMUL",[a,w,state[i]],shape=[bm,bn]))
    b.code.append(op("YIELD",args=products))
    prefix.append(op("LOOP",out,bounds+[zero]*slices,iv="step",state=state,body=b.code))
    b.code = prefix
    value = b.emit("ELEMENTWISE",out,fn="add",shape=[bm,bn]) if slices==2 else out[0]
    ptr,mask = b.view("C",(m,n),(row,col),(bm,bn))
    if gz > 1:
        needs_c = b.expr("cmp",z,b.const(0),pred="sgt")
        merge = [op("LOAD","old",[ptr,mask],shape=[bm,bn]),
                 op("ELEMENTWISE","merged",["old",value],shape=[bm,bn],fn="add"),
                 op("YIELD",args=["merged"])]
        b.code.append(op("IF","out",[needs_c],body=merge,otherwise=[op("YIELD",args=[value])]))
        value = "out"
    b.code.append(op("STORE",args=[ptr,value,mask]))
    return kernel(launch.get("symbol",launch["kernel"]),b.params,b.code,origin=origin,
                  resources={key:launch[key] for key in ("grid","block","smem","registers")},
                  source=dict(source,order=order))
