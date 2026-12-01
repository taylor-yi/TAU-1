"""Writes tb/vectors/top_jobs.txt for tb_systolic_array_top.sv.

Each job, in hex, whitespace separated:
  num_tiles  start_while_busy
  A  (N rows x K_total, row-major, BF16)
  B  (K_total rows x N, row-major, BF16)
  C  (N x N, row-major, FP32 expected)
K_total = SA_K * (num_tiles + 1). Jobs run back to back without a reset.
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rne_ref import gemm_tile  # noqa: E402

N = 4


def bf16(rng, elo=110, ehi=140):
    return rng.getrandbits(1) << 15 | rng.randint(elo, ehi) << 7 | rng.getrandbits(7)


def rand_mat(rng, rows, cols, **kw):
    return [[bf16(rng, **kw) for _ in range(cols)] for _ in range(rows)]


def jobs(rng, k):
    """(name, num_tiles, start_while_busy, A, B)"""
    out = []
    def add(name, nt, A=None, B=None, busy_start=0, **kw):
        kt = k * (nt + 1)
        A = A or rand_mat(rng, N, kt, **kw)
        B = B or rand_mat(rng, kt, N, **kw)
        out.append((name, nt, busy_start, A, B))

    add("single pass, num_tiles=0 (same as V2)", 0)
    add("two passes", 1)
    add("eight passes, num_tiles=7", 7)
    add("num_tiles=8 (top bit of the 4-bit count set)", 8)
    add("num_tiles=15 (max, K=256)", 15)
    add("back-to-back short job after a long one", 0)
    add("start pulsed while busy (must be ignored)", 2, busy_start=1)
    add("wide exponent range, lots of rounding", 3, elo=100, ehi=150)

    kt = k * 3                                       # sparse: exercises the skip path across chunks
    A = rand_mat(rng, N, kt)
    B = rand_mat(rng, kt, N)
    for i in range(N):
        for kk in range(kt):
            if rng.random() < 0.4:
                A[i][kk] = rng.choice([0x0000, 0x8000])
    for kk in range(kt):
        for j in range(N):
            if rng.random() < 0.4:
                B[kk][j] = 0x0000
    add("sparse operands (zero skip across chunks)", 2, A=A, B=B)

    kt = k * 2                                       # chunk 2 cancels chunk 1: tests C carried over exactly
    A1 = rand_mat(rng, N, k)
    A = [row + [x ^ 0x8000 for x in row] for row in A1]
    B1 = rand_mat(rng, k, N)
    B = B1 + B1
    add("chunk 2 negates chunk 1 (cancellation through C)", 1, A=A, B=B)
    return out


def main(path, k=16, seed=7):
    rng = random.Random(seed)
    js = jobs(rng, k)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for name, nt, busy_start, A, B in js:
            C = gemm_tile(A, B)
            f.write(f"// {name}\n")
            f.write(f"{nt:x} {busy_start:x}\n")
            for M, w in ((A, 4), (B, 4), (C, 8)):
                for row in M:
                    f.write(" ".join(f"{x:0{w}x}" for x in row) + "\n")
    print(f"wrote {len(js)} jobs to {path}")
    for idx, (name, nt, *_ ) in enumerate(js):
        print(f"  job {idx}: {name}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vectors/top_jobs.txt",
         k=int(sys.argv[2]) if len(sys.argv) > 2 else 16)
