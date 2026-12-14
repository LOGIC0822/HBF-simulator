"""JSON-serializable, structured SSA. Loops stay compact until a local check."""
import hashlib
import json
from math import prod


class Unsupported(ValueError):
    """Insufficient implementation evidence, or unsupported semantics."""


def require(ok, msg):
    if not ok:
        raise Unsupported(msg)


def op(kind, out=None, args=(), **attrs):
    return dict(kind=kind, out=([out] if isinstance(out, str) else list(out or [])),
                args=list(args), **attrs)


def walk(body):
    for node in body:
        yield node
        for key in ("body", "otherwise"):
            yield from walk(node.get(key, []))


def kernel(name, params, body, *, source, resources, origin, **extra):
    doc = dict(schema="v5.kernel/1", name=name, params=params, body=body,
               source=source, resources=resources, origin=origin, **extra)
    validate(doc)
    return doc


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(doc):
    return digest(json.dumps(doc, sort_keys=True, allow_nan=False).encode())


# Expressions build indices, masks, views and pure scalar terms. Only operations
# with service demand produce events. Memory masks are operands, never byte ratios.
EXPR = {"literal", "pid", "range", "expand", "broadcast", "addptr", "cast",
        "add", "sub", "mul", "min", "div", "and", "cmp", "select"}
COMPUTE = {"add", "sub", "mul", "div", "max", "cmp", "select", "exp", "log", "rsqrt", "cast"}


def validate(doc):
    require(doc["schema"] == "v5.kernel/1", "unknown schema")
    require(doc["origin"] in ("automatic", "template", "trace", "fixture"), "origin")
    require(doc.get("source") and doc.get("resources"), "missing provenance")

    def region(body, names, yields=None):
        for pos, n in enumerate(body):
            tag, out, args = n["kind"], n["out"], n["args"]
            missing = set(args) - names
            require(not missing, f"{tag} unknown operand(s) {missing}")
            require(len(set(out)) == len(out) and not names.intersection(out), f"duplicate {out}")
            dims = n.get("shape", [])
            require(all(type(d) is int and d > 0 for d in dims) and prod(dims) <= 2**24, "shape")
            if tag == "LOOP":
                local = [n["iv"], *n["state"]]
                require(len(args) == 3 + len(out) and len(out) == len(n["state"]), "loop state")
                require(len(set(local)) == len(local) and not names.intersection(local), "shadow")
                require(n.get("slots", 1) > 0, "invalid slot count")
                region(n["body"], names.union(local), len(out))
            elif tag == "IF":
                require(len(args) == 1 and (not out or "otherwise" in n), "branch results")
                for key in ("body", "otherwise"):
                    if key in n:
                        region(n[key], names.copy(), len(out) if out else None)
            elif tag == "YIELD":
                require(pos == len(body)-1 and len(args) == yields and not out, "yield arity")
            elif tag == "GUARD":
                require(len(args) == 1 and not out, "early return")
            elif tag in ("EXPR", "ELEMENTWISE"):
                fn = n["fn"]
                require(fn in (EXPR if tag == "EXPR" else COMPUTE), fn)
                count = (0 if fn in ("literal","pid","range") else
                         1 if fn in ("expand","broadcast","cast","exp","log","rsqrt") else
                         3 if fn == "select" else 2)
                require(len(args) == count and len(out) == 1, f"{fn} arity")
                if fn == "pid":
                    require(n["axis"] in (0,1,2), "axis")
            elif tag == "LOAD":
                require(1 <= len(args) <= 3 and len(out) == 1, "load arity")
            elif tag == "STORE":
                require(len(args) in (2,3) and not out, "store arity")
            elif tag == "MATMUL":
                require(len(args) == 3 and len(out) == 1, "dot arity")
            elif tag == "REDUCE":
                require(len(args) == len(out) == 1 and n["fn"] in ("max", "sum"), "reduction")
            else:
                raise Unsupported(f"unsupported IR operation {tag}")
            names.update(out)
        if yields is not None:
            require(body and body[-1]["kind"] == "YIELD", "missing yield")

    region(doc["body"], set(doc["params"]))
    require(any(n["kind"] == "STORE" for n in walk(doc["body"])), "no output")
