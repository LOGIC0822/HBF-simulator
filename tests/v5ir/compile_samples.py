"""Capture real compiler output for the frontend tests. Run inside the pinned image."""
import json
from pathlib import Path
import sys

OUT = Path(sys.argv[1])
OUT.mkdir(exist_ok=True, parents=True)


def tile_samples():
    import tilelang as tile
    import tilelang.language as T

    def sample(m, n, k, bm, bn, bk, stages):
        @T.prim_func
        def main(A: T.Tensor((m, k), "bfloat16"),
                 B: T.Tensor((k, n), "bfloat16"),
                 C: T.Tensor((m, n), "bfloat16")):
            with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=128) as (x, y):
                a = T.alloc_shared((bm, bk), "bfloat16")
                b = T.alloc_shared((bk, bn), "bfloat16")
                c = T.alloc_fragment((bm, bn), "float32")
                T.clear(c)
                for i in T.Pipelined(T.ceildiv(k, bk), num_stages=stages):
                    T.copy(A[y * bm, i * bk], a)
                    T.copy(B[i * bk, x * bn], b)
                    T.gemm(a, b, c)
                T.copy(c, C[y * bm, x * bn])
        return main

    for i, args in enumerate([(128, 128, 96, 64, 64, 32, 2),
                              (192, 256, 192, 64, 128, 64, 3)]):
        f = sample(*args)
        (OUT / f"tile{i}.tir").write_text(f.script())
        print(f.script() if not i else tile.__version__)
        from v5ir.tilelang import convert
        ir = convert(f, tile.__version__)
        (OUT / f"tile{i}.json").write_text(json.dumps(ir, indent=2))


if sys.argv[2] == "tile":
    tile_samples()
    sys.exit(0)

import triton
import triton.language as tl
import torch


@triton.jit
def row_norm(X, W, Y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, col < N, 0.).to(tl.float32)
    w = tl.load(W + col, col < N, 0.)
    mean = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(mean + 1.e-5) * w
    tl.store(Y + row * N + col, y, col < N)


@triton.jit
def tiled_mm(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(0, tl.cdiv(K, BK)):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(A + m[:, None] * K + k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0.)
        b = tl.load(B + k[:, None] * N + n[None, :],
                    (k[:, None] < K) & (n[None, :] < N), 0.)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def run():
    torch.manual_seed(1107)
    print(torch.cuda.get_device_name(), triton.__version__)
    records = []

    def export(tag, kernel, grid, args, shape, ref):
        out = args[-1]
        torch.testing.assert_close(out, ref.to(out.dtype), rtol=.016, atol=.016)
        for level in ("ttir", "ttgir", "ptx"):
            (OUT / f"{tag}.{level}").write_text(kernel.asm[level])
        (OUT / f"{tag}.json").write_text(json.dumps(kernel.metadata._asdict(), default=str))
        records.append(dict(name=tag, grid=grid, dtype="bf16", dims=shape,
                            addresses=[x.data_ptr() for x in args],
                            max_abs=float((out.float()-ref).abs().max()),
                            device=torch.cuda.get_device_name(), triton=triton.__version__,
                            torch=torch.__version__, regs=kernel.n_regs))
    rand = lambda *shape: torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    matrices = [
            (128, 128, 96, 64, 64, 32, 3), (99, 73, 83, 64, 64, 32, 3),
            (97, 131, 193, 32, 64, 64, 2)]
    lengths = [128,97,4096]
    if sys.argv[2]=="holdout":
        matrices = [(79, 117, 157, 32, 32, 32, 3), (160,96,144,64,32,32,3)]
        lengths = [383,1536]
    for i,(m,n,k,bm,bn,bk,stages) in enumerate(matrices):
        a, b = rand(m, k), rand(k, n)
        c = torch.empty((m, n), device="cuda", dtype=a.dtype)
        grid = [triton.cdiv(m, bm), triton.cdiv(n, bn), 1]
        fn = tiled_mm[tuple(grid)](a, b, c, m, n, k, bm, bn, bk, num_stages=stages)
        export(f"mm{i}", fn, grid, [a,b,c], [m,n,k,bm,bn,bk], a.float() @ b.float())
    for i, n in enumerate(lengths):
        x, w = rand(5, n), rand(n)
        y = torch.empty_like(x)
        fn = row_norm[(5,)](x,w,y,n,triton.next_power_of_2(n))
        ref = x.float() * torch.rsqrt(x.float().square().mean(1,keepdim=True)+1.e-5) * w
        export(f"norm{i}", fn, [5,1,1], [x,w,y], [5,n], ref)
    (OUT / "inputs.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    run()
