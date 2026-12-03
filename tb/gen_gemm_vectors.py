"""Vectors for tb_gemm_engine.sv (M3 GEMM Engine Spec, section 7).

For each test suite this builds the operand-buffer image (COLW / ROWW copies of
every matrix, spec section 4), a command list, the address streams the engine
should issue (T1), and the expected result-buffer image. Expected results come
from trn1_golden.gemm(..., mode="bitexact"); nothing here redoes the math.

Usage (from the repo root, conda python):
  python tb/gen_gemm_vectors.py                 all suites into tb/vectors/gemm/
  python tb/gen_gemm_vectors.py t2 t3           only these suites
  python tb/gen_gemm_vectors.py --op-depth 4096 --rs-depth 2048
Depths default to OP_DEPTH / RS_DEPTH in rtl/gemm_pkg.sv. A suite that does not
fit is split into parts (t4_p0, t4_p1, ...); each part is one image and one
back-to-back run with no reset in between.

Files per part, all $readmemh-able, under tb/vectors/gemm/:
  <part>_op.hex      OP_DEPTH words, 64 bits: 4 BF16, element 0 in bits [15:0]
  <part>_rs_exp.hex  RS_DEPTH words, 128 bits: 4 FP32, column 0 in bits [31:0].
                     Words no command writes hold the sentinel (rs_init.hex).
  <part>_cmds.hex    one 128-bit word per command, 8 x 16-bit fields, MSB first:
                     l_base r_base c_base m n k flags addr_off
                     flags[0] = expect_err. addr_off indexes <part>_addr.hex.
                     Ends with a word of all ones.
  <part>_addr.hex    one 32-bit word per operand read, in issue order:
                     {opw_addr[15:0], opn_addr[15:0]}. Reads with kk >= K are
                     not listed (the engine must skip them).
  <part>.txt         readable manifest: names, sizes, T, tiles, cycle formula
  rs_init.hex        RS_DEPTH sentinel words, preload the result buffer with it
  index.txt          every part name, one per line
"""
import argparse
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trn1_golden as g  # noqa: E402

N = g.ARRAY_N
CHUNK = g.K_CHUNK
MAX_K = 256
SENTINEL = 0xDEADBEEF
END_CMD = (1 << 128) - 1


def ceil4(x):
    return -(-x // N) * N


def pkg_depths(path=os.path.join(HERE, "..", "rtl", "gemm_pkg.sv")):
    txt = open(path).read()
    op = int(re.search(r"OP_DEPTH\s*=\s*(\d+)", txt).group(1))
    rs = int(re.search(r"RS_DEPTH\s*=\s*(\d+)", txt).group(1))
    return op, rs


# ============================================================ section 4: layouts
def pad(X, rows, cols):
    out = np.zeros((rows, cols), dtype=np.uint16)
    out[:X.shape[0], :X.shape[1]] = X
    return out


def pack_colw(X):
    """COLW copy: word a*Cn + c = X[4a..4a+3][c]. Returns list of 64-bit ints."""
    Rn, Cn = ceil4(X.shape[0]), ceil4(X.shape[1])
    Xp = pad(X, Rn, Cn)
    return [pack_bf16(Xp[4 * a:4 * a + 4, c]) for a in range(Rn // N) for c in range(Cn)]


def pack_roww(X):
    """ROWW copy: word b*Rn + r = X[r][4b..4b+3]. Returns list of 64-bit ints."""
    Rn, Cn = ceil4(X.shape[0]), ceil4(X.shape[1])
    Xp = pad(X, Rn, Cn)
    return [pack_bf16(Xp[r, 4 * b:4 * b + 4]) for b in range(Cn // N) for r in range(Rn)]


def pack_bf16(v):
    return sum(int(x) << (16 * i) for i, x in enumerate(v))


def unpack_bf16(w):
    return [(w >> (16 * i)) & 0xFFFF for i in range(N)]


def pack_fp32(v):
    return sum(int(x) << (32 * i) for i, x in enumerate(v))


# ============================================================ commands
class Mat:
    """A stored BF16 matrix. Copies are placed in the image the first time a command reads them."""
    _next = 0

    def __init__(self, X, name):
        self.X = np.asarray(X, dtype=np.uint16)
        self.name = name
        self.uid = Mat._next
        Mat._next += 1

    def words(self, copy):
        return pack_colw(self.X) if copy == "colw" else pack_roww(self.X)


class Cmd:
    """C = op(L) x op(R), with op = transpose when the flag is set (same as trn1_golden.gemm)."""

    def __init__(self, name, L, R, transL=False, transR=False, mkn=None, expect_err=False):
        self.name = name
        self.L, self.R = L, R
        self.transL, self.transR = transL, transR
        self.expect_err = expect_err
        if mkn is not None:
            self.m, self.k, self.n = mkn
        else:
            self.m, self.k = L.X.shape[::-1] if transL else L.X.shape
            k2, self.n = R.X.shape[::-1] if transR else R.X.shape
            assert self.k == k2, f"{name}: K mismatch {self.k} vs {k2}"
        self.C = None  # padded Mp x Np FP32 bits, filled by compute()

    @property
    def l_copy(self):
        return "roww" if self.transL else "colw"

    @property
    def r_copy(self):
        return "colw" if self.transR else "roww"

    def mb(self):
        return ceil4(self.m) // N

    def nb(self):
        return ceil4(self.n) // N

    def kn(self):
        return ceil4(self.k)

    def t(self):
        return (self.k - 1) // CHUNK

    def op_words(self):
        if self.expect_err:
            return {}
        return {(self.L.uid, self.l_copy): self.L, (self.R.uid, self.r_copy): self.R}

    def rs_words(self):
        return self.mb() * self.nb() * N


def golden_padded(args):
    """Golden result over the padded output (Mp x Np), so padded entries are checked too."""
    LX, RX, transL, transR, m, n = args
    Mp, Np = ceil4(m), ceil4(n)
    LX = pad(LX, LX.shape[0], Mp) if transL else pad(LX, Mp, LX.shape[1])
    RX = pad(RX, Np, RX.shape[1]) if transR else pad(RX, RX.shape[0], Np)
    C = g.gemm(LX, RX, transL=transL, transR=transR, mode="bitexact")
    return np.asarray(C, dtype=np.float32).view(np.uint32).copy()


# ============================================================ image building
class Part:
    def __init__(self, name, op_depth, rs_depth):
        self.name = name
        self.op_depth, self.rs_depth = op_depth, rs_depth
        self.op = {}
        self.rs = {}
        self.placed = {}  # (mat uid, copy) -> base
        self.op_ptr = 0
        self.rs_ptr = 0
        self.cmds = []  # (cmd, l_base, r_base, c_base, addr_off)
        self.addrs = []

    def fits(self, cmd):
        need = sum(len(M.words(key[1])) for key, M in cmd.op_words().items() if key not in self.placed)
        rs_need = cmd.rs_words() if not cmd.expect_err else 0
        return self.op_ptr + need <= self.op_depth and self.rs_ptr + max(rs_need, N) <= self.rs_depth

    def place(self, M, copy):
        key = (M.uid, copy)
        if key not in self.placed:
            words = M.words(copy)
            self.placed[key] = self.op_ptr
            for i, w in enumerate(words):
                self.op[self.op_ptr + i] = w
            self.op_ptr += len(words)
        return self.placed[key]

    def add(self, cmd):
        if cmd.expect_err:
            l_base = r_base = 0
            c_base = self.rs_ptr
            self.rs_ptr += max(cmd.rs_words(), N)  # region reserved, must stay sentinel
        else:
            l_base = self.place(cmd.L, cmd.l_copy)
            r_base = self.place(cmd.R, cmd.r_copy)
            c_base = self.rs_ptr
            self.rs_ptr += cmd.rs_words()
            write_result(self.rs, cmd, c_base)
        off = len(self.addrs)
        if not cmd.expect_err:
            self.addrs += addr_stream(cmd, l_base, r_base)
        self.cmds.append((cmd, l_base, r_base, c_base, off))


def write_result(rs, cmd, c_base):
    """Result ROWW: word c_base + tj*Mn + 4*ti + r = C[4ti+r][4tj..4tj+3]."""
    Mn = cmd.mb() * N
    for tj in range(cmd.nb()):
        for ti in range(cmd.mb()):
            for r in range(N):
                rs[c_base + tj * Mn + N * ti + r] = pack_fp32(cmd.C[N * ti + r, N * tj:N * tj + N])


def addr_stream(cmd, l_base, r_base):
    """Section 5/6: ti outer, tj inner, then chunks and steps; reads only while kk < K."""
    out = []
    kn = cmd.kn()
    for ti in range(cmd.mb()):
        for tj in range(cmd.nb()):
            for kk in range(CHUNK * (cmd.t() + 1)):
                if kk < cmd.k:
                    out.append((l_base + ti * kn + kk, r_base + tj * kn + kk))
    return out


def write_part(part, outdir):
    p = os.path.join(outdir, part.name)
    with open(p + "_op.hex", "w") as f:
        for a in range(part.op_depth):
            f.write(f"{part.op.get(a, 0):016x}\n")
    with open(p + "_rs_exp.hex", "w") as f:
        sent = pack_fp32([SENTINEL] * N)
        for a in range(part.rs_depth):
            f.write(f"{part.rs.get(a, sent):032x}\n")
    with open(p + "_cmds.hex", "w") as f:
        for cmd, lb, rb, cb, off in part.cmds:
            fields = [lb, rb, cb, cmd.m, cmd.n, cmd.k, int(cmd.expect_err), off]
            assert all(0 <= x < 1 << 16 for x in fields)
            f.write("".join(f"{x:04x}" for x in fields) + "\n")
        f.write(f"{END_CMD:032x}\n")
    with open(p + "_addr.hex", "w") as f:
        for w, n in part.addrs:
            f.write(f"{w:04x}{n:04x}\n")
    with open(p + ".txt", "w") as f:
        f.write(f"# {part.name}: {len(part.cmds)} commands, operand words used {part.op_ptr}/{part.op_depth}, "
                f"result words used {part.rs_ptr}/{part.rs_depth}\n")
        f.write("# per tile cycles = (T+1)*(16+2N) + N + c0; perf_cycles = tiles * that (spec section 5)\n")
        f.write("# idx name | l_base r_base c_base | M N K | T tiles reads | (T+1)*(16+2N)+N | err\n")
        for i, (cmd, lb, rb, cb, off) in enumerate(part.cmds):
            tiles = 0 if cmd.expect_err else cmd.mb() * cmd.nb()
            per = (cmd.t() + 1) * (CHUNK + 2 * N) + N if not cmd.expect_err else 0
            reads = 0 if cmd.expect_err else tiles * cmd.k
            f.write(f"{i} {cmd.name} | {lb:#x} {rb:#x} {cb:#x} | {cmd.m} {cmd.n} {cmd.k} | "
                    f"{cmd.t() if not cmd.expect_err else '-'} {tiles} {reads} | {per} | {int(cmd.expect_err)}\n")


# ============================================================ self-checks
def check_layout(part):
    """Read the image back through the engine's address formula and compare with op(L), op(R)."""
    for cmd, lb, rb, cb, off in part.cmds:
        if cmd.expect_err:
            continue
        Lop = cmd.L.X.T if cmd.transL else cmd.L.X
        Rop = cmd.R.X.T if cmd.transR else cmd.R.X
        Lp = pad(Lop, cmd.mb() * N, cmd.kn())
        Rp = pad(Rop, cmd.kn(), cmd.nb() * N)
        for ti in range(cmd.mb()):
            for kk in range(cmd.kn()):
                got = unpack_bf16(part.op[lb + ti * cmd.kn() + kk])
                assert got == list(Lp[N * ti:N * ti + N, kk]), f"{cmd.name}: west word ti={ti} kk={kk}"
        for tj in range(cmd.nb()):
            for kk in range(cmd.kn()):
                got = unpack_bf16(part.op[rb + tj * cmd.kn() + kk])
                assert got == list(Rp[kk, N * tj:N * tj + N]), f"{cmd.name}: north word tj={tj} kk={kk}"


def check_numpy(cmd):
    """Golden vs float64 numpy matmul. Bound: |err| <= (K+2) * 2^-24 * (|L| @ |R|) + K * 2^-126, the
    standard bound for K sequential FP32 adds plus flush-to-zero; BF16 x BF16 products are exact in
    FP32. Where the exact sum leaves FP32 range, the golden result must be Inf of the same sign."""
    Lop = cmd.L.X.T if cmd.transL else cmd.L.X
    Rop = cmd.R.X.T if cmd.transR else cmd.R.X
    with np.errstate(invalid="ignore"):
        Lf = g.bf16_to_f32(Lop).astype(np.float64)
        Rf = g.bf16_to_f32(Rop).astype(np.float64)
        got = cmd.C[:cmd.m, :cmd.n].view(np.float32).astype(np.float64)
    pad_ok = not cmd.C[cmd.m:, :].any() and not cmd.C[:, cmd.n:].any()
    if not (np.isfinite(Lf).all() and np.isfinite(Rf).all()):
        return pad_ok, 0, "skipped (Inf/NaN operands)"
    fmax = float(np.finfo(np.float32).max)
    with np.errstate(over="ignore", invalid="ignore"):
        ref = Lf @ Rf
        bound = (cmd.k + 2) * 2.0 ** -24 * (np.abs(Lf) @ np.abs(Rf)) + cmd.k * 2.0 ** -126
        # running sums in k order: once one leaves FP32 range the accumulator is Inf (or NaN) for good
        prefix = np.abs(np.cumsum(Lf[:, :, None] * Rf[None, :, :], axis=1)).max(axis=1)
        big = prefix + bound >= fmax
        bad = ~(np.abs(got - ref) <= bound) & ~big
        bad |= big & np.isfinite(got) & (prefix - bound > fmax)
        ratio = np.max(np.where(big, 0, np.abs(got - ref) / bound))
    note = f"max err/bound {ratio:.3f}" + (f", {int(big.sum())} entries overflow FP32 mid-sum" if big.any() else "")
    return pad_ok, int(bad.sum()), note


# ============================================================ test suites (spec section 7)
def bf16(rng, elo=110, ehi=140):
    return rng.getrandbits(1) << 15 | rng.randint(elo, ehi) << 7 | rng.getrandbits(7)


def rand_mat(rng, rows, cols, name, **kw):
    return Mat([[bf16(rng, **kw) for _ in range(cols)] for _ in range(rows)], name)


def t1(rng):
    """Address streams: the 3 GEMM modes at 8x8x8."""
    W, A, dZ = (rand_mat(rng, 8, 8, s) for s in ("W", "A", "dZ"))
    return [Cmd("T1 forward W x A", W, A),
            Cmd("T1 input grad W^T x dZ", W, dZ, transL=True),
            Cmd("T1 weight grad dZ x A^T", dZ, A, transR=True)]


def t2(rng):
    """One tile, K = 1, 4, 15, 16."""
    return [Cmd(f"T2 4x4 K={k}", rand_mat(rng, 4, k, "L"), rand_mat(rng, k, 4, "R")) for k in (1, 4, 15, 16)]


def t3(rng):
    """Multi-chunk, K = 17, 32, 64, 256."""
    return [Cmd(f"T3 4x4 K={k}", rand_mat(rng, 4, k, "L"), rand_mat(rng, k, 4, "R")) for k in (17, 32, 64, 256)]


def t4(rng, count=50):
    """Ragged shapes, each dim 1..40, cycling through all 4 transpose combinations."""
    out = []
    shapes = [(7, 10, 40)] + [tuple(rng.randint(1, 40) for _ in range(3)) for _ in range(count - 1)]
    for i, (m, n, k) in enumerate(shapes):
        tl, tr = bool(i & 1), bool(i & 2)
        L = rand_mat(rng, k, m, "L^T") if tl else rand_mat(rng, m, k, "L")
        R = rand_mat(rng, n, k, "R^T") if tr else rand_mat(rng, k, n, "R")
        out.append(Cmd(f"T4 {m}x{n}x{k} transL={int(tl)} transR={int(tr)}", L, R, tl, tr))
    return out


def training_gemms(rng, cfg, dims, batch):
    """The 5 GEMMs of one 2-layer training step, called the way trn1_golden.MLP calls gemm."""
    d0, d1, d2 = dims
    X = rand_mat(rng, d0, batch, f"{cfg}.X")
    W1 = rand_mat(rng, d1, d0, f"{cfg}.W1")
    A1 = rand_mat(rng, d1, batch, f"{cfg}.A1")
    W2 = rand_mat(rng, d2, d1, f"{cfg}.W2")
    dZ2 = rand_mat(rng, d2, batch, f"{cfg}.dZ2")
    dZ1 = rand_mat(rng, d1, batch, f"{cfg}.dZ1")
    return [Cmd(f"T5 {cfg} fwd L1 W1 x X", W1, X),
            Cmd(f"T5 {cfg} fwd L2 W2 x A1", W2, A1),
            Cmd(f"T5 {cfg} input grad W2^T x dZ2", W2, dZ2, transL=True),
            Cmd(f"T5 {cfg} weight grad dZ2 x A1^T", dZ2, A1, transR=True),
            Cmd(f"T5 {cfg} weight grad dZ1 x X^T", dZ1, X, transR=True)]


def t5(rng):
    """Training shapes: Config A (8-12-8, B=4) and Config B (64-32-10, B=16)."""
    return training_gemms(rng, "cfgA", (8, 12, 8), 4) + training_gemms(rng, "cfgB", (64, 32, 10), 16)


def t6(rng):
    """Values: signed zeros, cancellation across chunks, Inf, NaN, wide exponents."""
    out = []
    L = rand_mat(rng, 8, 40, "L")
    R = rand_mat(rng, 40, 8, "R")
    for X in (L.X, R.X):
        mask = np.array([[rng.random() < 0.4 for _ in range(X.shape[1])] for _ in range(X.shape[0])])
        X[mask] = [rng.choice([0x0000, 0x8000]) for _ in range(int(mask.sum()))]
    out.append(Cmd("T6 sparse, signed zeros, 8x8x40", L, R))

    L1 = rand_mat(rng, 8, 16, "L").X
    R1 = rand_mat(rng, 16, 8, "R").X
    out.append(Cmd("T6 chunk 2 cancels chunk 1, 8x8x32", Mat(np.hstack([L1, L1 ^ 0x8000]), "L"),
                   Mat(np.vstack([R1, R1]), "R")))

    L = rand_mat(rng, 8, 20, "L")
    R = rand_mat(rng, 20, 8, "R")
    L.X[0, 3] = 0x7F80   # +Inf
    L.X[1, 5] = 0xFF80   # -Inf
    L.X[2, 7] = 0x7F80
    R.X[7, 2] = 0xFF80   # +Inf x -Inf lands in C[2][2]
    L.X[3, 17] = 0x7F80
    R.X[17, :] = 0       # Inf x 0 is skipped by the PE: row 3 stays finite
    L.X[4, 9] = 0x7FC1   # NaN
    R.X[11, 6] = 0xFFA0  # NaN with another payload
    out.append(Cmd("T6 Inf and NaN, 8x8x20", L, R))

    out.append(Cmd("T6 wide exponents, 8x8x48", rand_mat(rng, 8, 48, "L", elo=64, ehi=190),
                   rand_mat(rng, 48, 8, "R", elo=64, ehi=190)))
    out.append(Cmd("T6 near overflow, 4x4x32", rand_mat(rng, 4, 32, "L", elo=188, ehi=190),
                   rand_mat(rng, 32, 4, "R", elo=188, ehi=190)))
    return out


def t7(rng):
    """Protocol: short commands back to back, bad commands in between."""
    z = Mat(np.zeros((4, 4), np.uint16), "unused")
    good = lambda k, s: Cmd(f"T7 back-to-back 4x4 K={k} ({s})", rand_mat(rng, 4, k, "L"), rand_mat(rng, k, 4, "R"))
    bad = lambda m, n, k: Cmd(f"T7 bad M={m} N={n} K={k}", z, z, mkn=(m, k, n), expect_err=True)
    return [good(1, "a"), good(1, "b"), bad(4, 4, 0), good(16, "c"), bad(4, 4, 257),
            good(17, "d"), bad(0, 4, 8), bad(4, 0, 8), good(3, "e")]


SUITES = {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5, "t6": t6, "t7": t7}


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suites", nargs="*", default=list(SUITES))
    ap.add_argument("--out", default=os.path.join(HERE, "vectors", "gemm"))
    ap.add_argument("--op-depth", type=int)
    ap.add_argument("--rs-depth", type=int)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    op_d, rs_d = pkg_depths()
    op_d, rs_d = a.op_depth or op_d, a.rs_depth or rs_d
    os.makedirs(a.out, exist_ok=True)

    suites = {}
    for s in a.suites:
        suites[s] = SUITES[s](random.Random(f"{a.seed}-{s}"))
    work = [c for cmds in suites.values() for c in cmds if not c.expect_err]
    for c in work:
        assert 1 <= c.k <= MAX_K, c.name
    print(f"computing {len(work)} golden GEMMs ({sum(ceil4(c.m) * ceil4(c.n) * c.k for c in work)} MACs)...")
    args = [(c.L.X, c.R.X, c.transL, c.transR, c.m, c.n) for c in work]
    with ProcessPoolExecutor(a.jobs) as ex:
        for c, C in zip(work, ex.map(golden_padded, args)):
            c.C = C

    names, fails = [], 0
    for s, cmds in suites.items():
        parts = []
        for c in cmds:
            if not parts or not parts[-1].fits(c):
                parts.append(Part(f"{s}_p{len(parts)}", op_d, rs_d))
                assert parts[-1].fits(c), f"{c.name} alone does not fit OP_DEPTH={op_d} / RS_DEPTH={rs_d}"
            parts[-1].add(c)
        if len(parts) == 1:
            parts[0].name = s
        for p in parts:
            check_layout(p)
            write_part(p, a.out)
            names.append(p.name)
        for c in cmds:
            if c.expect_err:
                continue
            pad_ok, nbad, note = check_numpy(c)
            ok = pad_ok and nbad == 0
            fails += not ok
            if not ok:
                print(f"  [FAIL] {c.name}: padding zero={pad_ok}, {nbad} outside bound, {note}")
        print(f"{s}: {len(cmds)} commands in {len(parts)} part(s): {', '.join(p.name for p in parts)}")

    with open(os.path.join(a.out, "rs_init.hex"), "w") as f:
        f.write(f"{pack_fp32([SENTINEL] * N):032x}\n" * rs_d)
    with open(os.path.join(a.out, "index.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    print(f"layout round-trip PASS; numpy check {'PASS' if not fails else f'{fails} FAIL'}; wrote {a.out}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
