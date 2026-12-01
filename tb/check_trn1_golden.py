"""Self-checks for the TRN-1 golden model assignment.

Usage (from the folder that holds trn1_golden.py and golden_bitexact.py):
    python3 check_trn1_golden.py          # every part
    python3 check_trn1_golden.py 1 2      # only parts 1 and 2

A check that hits an unfinished TODO reports TODO instead of FAIL.
These checks test behavior, not your exact code. Passing them does not prove
the model is bit-exact against the RTL; that comes later, from RTL vectors.
"""
import struct
import sys
import traceback

import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trn1_golden as g
from golden_bitexact import dot_fp32, mac  # noqa: E402

RESULTS = []


def check(part, name):
    def wrap(fn):
        RESULTS.append((part, name, fn))
        return fn
    return wrap


def rne_reference(f):
    """Round-to-nearest-even FP32 -> BF16 using struct, normal numbers only."""
    bits = struct.unpack('>I', struct.pack('>f', f))[0]
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFFFFFF) >> 16


def rand_bf16(rng, shape, lo=-4.0, hi=4.0, zero_frac=0.0):
    x = rng.uniform(lo, hi, size=shape).astype(np.float32)
    if zero_frac:
        x[rng.random(shape) < zero_frac] = 0.0
    return g.f32_to_bf16_rne(x)


# ---------------------------------------------------------------- Part 1
@check(1, "bf16_to_f32 on exact values")
def _():
    vals = np.array([0x3F80, 0xBF80, 0x4000, 0x0000, 0x8000, 0x7F80, 0xFF80], dtype=np.uint16)
    want = np.array([1.0, -1.0, 2.0, 0.0, -0.0, np.inf, -np.inf], dtype=np.float32)
    got = g.bf16_to_f32(vals)
    assert got.dtype == np.float32, f"want float32 out, got {got.dtype}"
    assert np.array_equal(got, want), f"got {got}"
    assert np.isnan(g.bf16_to_f32(np.array([0x7FC0], np.uint16)))[0]


@check(1, "bf16_to_f32 flushes subnormals to zero")
def _():
    got = g.bf16_to_f32(np.array([0x0001, 0x007F, 0x8040], dtype=np.uint16))
    assert np.all(got == 0), f"subnormal BF16 inputs should read as zero, got {got}"


@check(1, "f32_to_bf16_trunc")
def _():
    x = np.float32(1.0 + 3 * 2 ** -8)
    assert int(g.f32_to_bf16_trunc(x)) == 0x3F81, hex(int(g.f32_to_bf16_trunc(x)))
    assert int(g.f32_to_bf16_trunc(np.float32(-1.0 - 2 ** -7 - 2 ** -9))) == 0xBF81


@check(1, "f32_to_bf16_rne ties and random normals")
def _():
    assert int(g.f32_to_bf16_rne(np.float32(1.0 + 2 ** -8))) == 0x3F80, "tie should go to even (down)"
    assert int(g.f32_to_bf16_rne(np.float32(1.0 + 3 * 2 ** -8))) == 0x3F82, "tie should go to even (up)"
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(5000) * 2.0 ** rng.integers(-30, 30, 5000)).astype(np.float32)
    got = g.f32_to_bf16_rne(x)
    want = np.array([rne_reference(float(v)) for v in x], dtype=np.uint16)
    bad = np.nonzero(got != want)[0]
    assert bad.size == 0, f"{bad.size} mismatches, first x={x[bad[0]]!r} got {int(got[bad[0]]):#06x} want {int(want[bad[0]]):#06x}"


@check(1, "f32_to_bf16_rne special values")
def _():
    assert int(g.f32_to_bf16_rne(np.float32(np.nan))) == 0x7FC0, "NaN should become canonical 0x7FC0"
    assert int(g.f32_to_bf16_rne(np.float32(np.inf))) == 0x7F80
    assert int(g.f32_to_bf16_rne(np.float32(1e-39))) & 0x7FFF == 0, "subnormal results flush to zero"
    big = np.float32(3.4e38)
    assert int(g.f32_to_bf16_rne(big)) == 0x7F80, "rounds past max BF16 -> Inf under RNE"


# ---------------------------------------------------------------- Part 2
def gemm_oracle(L, R):
    M, K = L.shape
    _, N = R.shape
    out = np.zeros((M, N), dtype=np.uint32)
    for i in range(M):
        for j in range(N):
            out[i, j] = dot_fp32([int(v) for v in L[i]], [int(v) for v in R[:, j]])
    return out.view(np.float32)


@check(2, "gemm bit-exact, one pass (4x16 x 16x4)")
def _():
    rng = np.random.default_rng(1)
    L, R = rand_bf16(rng, (4, 16)), rand_bf16(rng, (16, 4))
    got = g.gemm(L, R)
    assert got.shape == (4, 4) and got.dtype == np.float32
    assert np.array_equal(got.view(np.uint32), gemm_oracle(L, R).view(np.uint32))


@check(2, "accumulator rounds to nearest even (matches RTL fp32_add)")
def _():
    from golden_bitexact import mac
    # 0x3980 * 0x3980 = 2^-24, exactly half an ULP of 1.0: a tie.
    assert mac(0x3980, 0x3980, 0x3F800000) == 0x3F800000, "tie with even LSB should round down"
    assert mac(0x3980, 0x3980, 0x3F800001) == 0x3F800002, "tie with odd LSB should round up (RTZ gives 0x3F800001)"
    # (2 - 2^-23) + 2^-23 is a tie on an odd LSB: rounds up and carries out of the mantissa -> 2.0
    assert mac(0x3400, 0x3F80, 0x3FFFFFFF) == 0x40000000, "carry-out of rounding should give 2.0"


@check(2, "gemm bit-exact, ragged shapes and K > 16")
def _():
    rng = np.random.default_rng(2)
    for M, K, N in [(10, 32, 16), (6, 64, 3), (5, 10, 7), (8, 1, 8)]:
        L, R = rand_bf16(rng, (M, K), zero_frac=0.2), rand_bf16(rng, (K, N))
        got = g.gemm(L, R)
        assert got.shape == (M, N), f"shape {got.shape} for {(M, K, N)}"
        want = gemm_oracle(L, R)
        bad = np.argwhere(got.view(np.uint32) != want.view(np.uint32))
        assert bad.size == 0, f"M,K,N={M, K, N}: first mismatch at {tuple(bad[0])}"


@check(2, "gemm transposes")
def _():
    rng = np.random.default_rng(3)
    W, dZ, A = rand_bf16(rng, (10, 32)), rand_bf16(rng, (10, 16)), rand_bf16(rng, (32, 16))
    assert np.array_equal(g.gemm(W, dZ, transL=True).view(np.uint32), gemm_oracle(W.T, dZ).view(np.uint32))
    assert np.array_equal(g.gemm(dZ, A, transR=True).view(np.uint32), gemm_oracle(dZ, A.T).view(np.uint32))


@check(2, "gemm ref and fast modes agree with float64")
def _():
    rng = np.random.default_rng(4)
    L, R = rand_bf16(rng, (9, 20)), rand_bf16(rng, (20, 6))
    exact = g.bf16_to_f32(L).astype(np.float64) @ g.bf16_to_f32(R).astype(np.float64)
    assert np.allclose(g.gemm(g.bf16_to_f32(L).astype(np.float64), g.bf16_to_f32(R).astype(np.float64), mode="ref"), exact)
    assert np.allclose(g.gemm(L, R, mode="fast"), exact, rtol=1e-5, atol=1e-5)


@check(2, "cycle and pass counting")
def _():
    rng = np.random.default_rng(5)
    g.STATS.reset()
    g.gemm(rand_bf16(rng, (8, 32)), rand_bf16(rng, (32, 8)))
    assert g.STATS.tiles == 4, f"8x8 output on a 4x4 array is 4 tiles, got {g.STATS.tiles}"
    assert g.STATS.passes == 8, f"K=32 is 2 passes per tile, got {g.STATS.passes}"
    assert g.STATS.useful_macs == 8 * 8 * 32
    assert g.STATS.cycles > 8 * 16, "cycles should include fill and drain"


# ---------------------------------------------------------------- Part 3
@check(3, "vector ops")
def _():
    Z = np.array([[1.0, -2.0], [-0.5, 3.0]], dtype=np.float32)
    b = np.array([1.0, -1.0], dtype=np.float32)
    assert np.array_equal(g.bias_add(Z, b), np.array([[2.0, -1.0], [-1.5, 2.0]], np.float32))
    A, mask = g.relu(Z)
    assert np.array_equal(A, np.array([[1.0, 0.0], [0.0, 3.0]], np.float32))
    assert mask.dtype == bool and mask.tolist() == [[True, False], [False, True]]
    assert np.array_equal(g.relu_bwd(np.ones_like(Z), mask), mask.astype(np.float32))
    assert np.array_equal(g.loss_mse_grad(Z, np.zeros_like(Z)), Z)
    assert np.array_equal(g.rowsum(Z), np.array([-1.0, 2.5], np.float32))


@check(3, "rowsum adds in a fixed order (column 0 first)")
def _():
    dZ = np.array([[1e8, 1.0, -1e8, 1.0]], dtype=np.float32)
    assert g.rowsum(dZ)[0] == np.float32(1.0), "sequential FP32 sum, j ascending, should give 1.0"


# ---------------------------------------------------------------- Part 4
@check(4, "LFSR16 is maximal length")
def _():
    lf = g.LFSR16(0xACE1)
    seen = set()
    for _ in range(65535):
        v = lf.next()
        assert 0 < v < 65536, f"LFSR produced {v}"
        seen.add(v)
    assert len(seen) == 65535, f"period should be 65535, saw {len(seen)} distinct states"


@check(4, "SR leaves representable values unchanged")
def _():
    for v in [1.0, -3.5, 0.0, 65280.0]:
        for r in [0, 1, 0x8000, 0xFFFF]:
            assert int(g.f32_to_bf16_sr(np.float32(v), r)) == int(g.f32_to_bf16_trunc(np.float32(v)))


@check(4, "SR special values and overflow")
def _():
    assert int(g.f32_to_bf16_sr(np.float32(np.nan), 0xFFFF)) == 0x7FC0
    assert int(g.f32_to_bf16_sr(np.float32(-np.inf), 0xFFFF)) == 0xFF80
    big = np.float32(3.4e38)
    assert int(g.f32_to_bf16_sr(big, 0xFFFF)) == 0x7F7F, "should saturate to max finite"
    assert int(g.f32_to_bf16_sr(-big, 0xFFFF)) == 0xFF7F


@check(4, "SR is unbiased")
def _():
    lf = g.LFSR16(0x1234)
    x = np.float32(1.0 + 0.3 * 2 ** -7)
    vals = [float(g.bf16_to_f32(np.uint16(g.f32_to_bf16_sr(x, lf.next())))) for _ in range(20000)]
    err = np.mean(vals) - float(x)
    assert abs(err) < 2 ** -7 * 0.02, f"mean error {err:.3g} is too large"
    assert set(np.round(vals, 6)) == {1.0, round(1 + 2 ** -7, 6)}, "should only round to the two neighbors"


# ---------------------------------------------------------------- Part 5
@check(5, "backward matches finite differences (mode 1)")
def _():
    rng = np.random.default_rng(6)
    sizes, B = [5, 7, 3], 4
    X, T = rng.normal(size=(5, B)), rng.normal(size=(3, B))
    net = g.MLP(sizes, mode=1, seed=3)
    net.forward(X)
    grads = net.backward(T)
    for name in ["W1", "b1", "W2", "b2"]:
        p = net.store[name]
        idx = tuple(rng.integers(0, s) for s in p.shape)
        h = 1e-6
        old = p[idx]
        p[idx] = old + h
        lp = g.mse_loss(net.forward(X), T)
        p[idx] = old - h
        lm = g.mse_loss(net.forward(X), T)
        p[idx] = old
        numeric = (lp - lm) / (2 * h) * B  # 1/B is folded into eta, so grads are B x dLoss
        assert np.isclose(grads[name][idx], numeric, rtol=1e-4, atol=1e-6), \
            f"{name}{idx}: backward {grads[name][idx]:.6g} vs numeric {numeric:.6g}"


@check(5, "bf16 modes store weights as uint16, mode 2 as float32")
def _():
    assert g.MLP([8, 12, 8], mode=2).store["W1"].dtype == np.float32
    for m in (3, 4):
        assert g.MLP([8, 12, 8], mode=m).store["W1"].dtype == np.uint16


@check(5, "swamping: tiny updates vanish in mode 3, survive in modes 2 and 4")
def _():
    X, T = g.config_a_data(8, seed=2)
    moved = {}
    for m in (2, 3, 4):
        net = g.MLP([8, 12, 8], mode=m, seed=0)
        before = net.weights_fp64()["W1"].copy()
        for _ in range(4):
            net.step(X[:, :4], T[:, :4], eta=1e-5)
        moved[m] = np.mean(net.weights_fp64()["W1"] != before)
    assert moved[3] < 0.05, f"mode 3 changed {moved[3]:.0%} of W1; expected almost none"
    assert moved[2] > 0.5 and moved[4] > 0.02, f"modes 2 and 4 should move weights: {moved}"


# ---------------------------------------------------------------- Part 6
@check(6, "Config A trains in mode 2 and tracks mode 1")
def _():
    X, T = g.config_a_data()
    _, l1 = g.train([8, 12, 8], X, T, mode=1, eta=0.05, batch=4, epochs=10)
    _, l2 = g.train([8, 12, 8], X, T, mode=2, eta=0.05, batch=4, epochs=10)
    assert l2[-1] < 0.5 * l2[0], f"loss should drop: {l2[0]:.3f} -> {l2[-1]:.3f}"
    assert abs(l2[-1] - l1[-1]) < 0.1 * l1[0], f"mode 2 ends at {l2[-1]:.3f}, mode 1 at {l1[-1]:.3f}"


def main():
    parts = {int(a) for a in sys.argv[1:]} or {1, 2, 3, 4, 5, 6}
    counts = {"PASS": 0, "FAIL": 0, "TODO": 0}
    for part, name, fn in RESULTS:
        if part not in parts:
            continue
        try:
            fn()
            status, msg = "PASS", ""
        except NotImplementedError as e:
            status, msg = "TODO", str(e)
        except Exception as e:  # noqa: BLE001
            status = "FAIL"
            msg = f"{type(e).__name__}: {e}"
            if not isinstance(e, AssertionError):
                msg += "\n" + traceback.format_exc(limit=-2)
        counts[status] += 1
        print(f"[{status}] part {part}: {name}" + (f"\n        {msg}" if msg else ""))
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['TODO']} not started")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
