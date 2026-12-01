"""TRN-1 golden model -- SOLUTION (private, for checking the tests)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tb.golden_bitexact import mac  # noqa: E402

ARRAY_N = 4
K_CHUNK = 16
LFSR_TAPS = 0xB400


# ============================================================ Part 1
def f32_bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def bits_f32(u):
    return np.asarray(u, dtype=np.uint32).view(np.float32)


def bf16_to_f32(b):
    b = np.asarray(b, dtype=np.uint16)
    u = b.astype(np.uint32) << np.uint32(16)
    exp = (u >> np.uint32(23)) & np.uint32(0xFF)
    u = np.where(exp == 0, u & np.uint32(0x80000000), u)
    return bits_f32(u)


def _flush_bf16(out):
    exp = (out >> np.uint16(7)) & np.uint16(0xFF)
    return np.where(exp == 0, out & np.uint16(0x8000), out).astype(np.uint16)


def f32_to_bf16_trunc(x):
    u = f32_bits(x)
    out = (u >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    out = np.where(nan, np.uint16(0x7FC0), out).astype(np.uint16)
    return _flush_bf16(out)


def f32_to_bf16_rne(x):
    u = f32_bits(x).astype(np.uint64)
    lsb = (u >> 16) & 1
    r = (u + 0x7FFF + lsb) >> 16
    out = (r & 0xFFFF).astype(np.uint16)
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    out = np.where(nan, np.uint16(0x7FC0), out).astype(np.uint16)
    return _flush_bf16(out)


# ============================================================ Part 2
class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.passes = 0
        self.tiles = 0
        self.cycles = 0
        self.useful_macs = 0


STATS = Stats()

def pass_cycles(k):
    n = ARRAY_N
    return (k + n - 1) + (n + 1) + n + 1


def run_pass(L_tile, R_tile, acc):
    n, k = L_tile.shape
    for i in range(n):
        for j in range(n):
            a = int(acc[i, j])
            for kk in range(k):
                a = mac(int(L_tile[i, kk]), int(R_tile[kk, j]), a)
            acc[i, j] = a
    return acc


def _pad(X, rows, cols):
    out = np.zeros((rows, cols), dtype=X.dtype)
    out[:X.shape[0], :X.shape[1]] = X
    return out


def gemm(L, R, transL=False, transR=False, mode="bitexact"):
    L = np.asarray(L)
    R = np.asarray(R)
    if transL:
        L = L.T
    if transR:
        R = R.T
    M, K = L.shape
    K2, N = R.shape
    assert K == K2
    if mode == "ref":
        return L.astype(np.float64) @ R.astype(np.float64)
    if mode == "fast":
        return (bf16_to_f32(L).astype(np.float32) @ bf16_to_f32(R).astype(np.float32)).astype(np.float32)
    n = ARRAY_N
    Mp = -(-M // n) * n
    Np = -(-N // n) * n
    Kp = -(-K // K_CHUNK) * K_CHUNK
    Lp = _pad(L.astype(np.uint16), Mp, Kp)
    Rp = _pad(R.astype(np.uint16), Kp, Np)
    C = np.zeros((Mp, Np), dtype=np.uint32)
    for ti in range(0, Mp, n):
        for tj in range(0, Np, n):
            acc = np.zeros((n, n), dtype=np.uint32)
            for k0 in range(0, Kp, K_CHUNK):
                run_pass(Lp[ti:ti + n, k0:k0 + K_CHUNK], Rp[k0:k0 + K_CHUNK, tj:tj + n], acc)
                STATS.passes += 1
                STATS.cycles += pass_cycles(K_CHUNK)
            C[ti:ti + n, tj:tj + n] = acc
            STATS.tiles += 1
    STATS.useful_macs += M * N * K
    return bits_f32(C[:M, :N]).copy()


# ============================================================ Part 3
def bias_add(Z, b):
    return Z + b.reshape(-1, 1).astype(Z.dtype)


def relu(Z):
    mask = Z > 0
    return np.where(mask, Z, np.zeros_like(Z)), mask


def relu_bwd(dA, mask):
    return np.where(mask, dA, np.zeros_like(dA))


def loss_mse_grad(out, target):
    return out - target.astype(out.dtype)


def rowsum(dZ):
    acc = np.zeros(dZ.shape[0], dtype=dZ.dtype)
    for j in range(dZ.shape[1]):
        acc = acc + dZ[:, j]
    return acc


def mse_loss(out, target):
    d = np.asarray(out, np.float64) - np.asarray(target, np.float64)
    return float(np.mean(np.sum(d * d, axis=0)) / 2)


# ============================================================ Part 4
class LFSR16:
    def __init__(self, seed):
        assert seed & 0xFFFF
        self.state = seed & 0xFFFF

    def next(self):
        lsb = self.state & 1
        self.state >>= 1
        if lsb:
            self.state ^= LFSR_TAPS
        return self.state


def f32_to_bf16_sr(x, r):
    x = np.float32(x)
    if np.isnan(x):
        return np.uint16(0x7FC0)
    u = int(f32_bits(x))
    if np.isinf(x):
        return np.uint16(u >> 16)
    sign = u & 0x80000000
    s = ((u & 0x7FFFFFFF) + (int(r) & 0xFFFF)) >> 16
    if ((s >> 7) & 0xFF) == 0xFF:
        s = 0x7F7F
    out = (sign >> 16) | s
    if ((out >> 7) & 0xFF) == 0:
        out &= 0x8000
    return np.uint16(out)


class SRUnit:
    def __init__(self, lanes=8, seed=0xACE1):
        self.lanes = [LFSR16((seed + 0x1111 * i) & 0xFFFF or 1) for i in range(lanes)]

    def round(self, x):
        x = np.asarray(x, dtype=np.float32)
        flat = x.reshape(-1)
        out = np.empty(flat.shape, dtype=np.uint16)
        for idx, v in enumerate(flat):
            out[idx] = f32_to_bf16_sr(v, self.lanes[idx % len(self.lanes)].next())
        return out.reshape(x.shape)


# ============================================================ Part 5
MODES = {1: "reference", 2: "mixed", 3: "bf16_rne", 4: "bf16_sr"}


class MLP:
    def __init__(self, sizes, mode, seed=0):
        self.mode = mode
        rng = np.random.default_rng(seed)
        self.params = {}
        for l in range(1, len(sizes)):
            fan_in = sizes[l - 1]
            W = rng.normal(0, np.sqrt(2.0 / fan_in), size=(sizes[l], fan_in))
            self.params[f"W{l}"] = W
            self.params[f"b{l}"] = np.zeros(sizes[l])
        self.L = len(sizes) - 1
        if mode == 1:
            self.store = {k: v.astype(np.float64) for k, v in self.params.items()}
        elif mode == 2:
            self.store = {k: v.astype(np.float32) for k, v in self.params.items()}
        else:
            self.store = {k: f32_to_bf16_rne(v.astype(np.float32)) for k, v in self.params.items()}
        self.sr = SRUnit()
        self.gemm_mode = "ref" if mode == 1 else "bitexact"

    def weight(self, name):
        s = self.store[name]
        if self.mode == 1:
            return s
        if self.mode == 2:
            return f32_to_bf16_rne(s)
        return s

    def bias(self, name):
        s = self.store[name]
        if self.mode in (1, 2):
            return s
        return bf16_to_f32(s)

    def to_operand(self, x):
        if self.mode == 1:
            return np.asarray(x, dtype=np.float64)
        return f32_to_bf16_rne(np.asarray(x, dtype=np.float32))

    def to_fp(self, x):
        if self.mode == 1:
            return np.asarray(x, dtype=np.float64)
        return np.asarray(x, dtype=np.float32)

    def operand_value(self, op):
        if self.mode == 1:
            return op
        return bf16_to_f32(op)

    def forward(self, X):
        self.stash = {"A0": self.to_operand(X)}
        A = self.stash["A0"]
        for l in range(1, self.L + 1):
            Z = self.to_fp(gemm(self.weight(f"W{l}"), A, mode=self.gemm_mode))
            Z = bias_add(Z, self.bias(f"b{l}"))
            if l < self.L:
                Aout, mask = relu(Z)
                self.stash[f"mask{l}"] = mask
                A = self.to_operand(Aout)
                self.stash[f"A{l}"] = A
            else:
                self.out = Z
        return self.out

    def backward(self, T):
        self.grads = {}
        dZ_fp = loss_mse_grad(self.out, self.to_fp(T))
        for l in range(self.L, 0, -1):
            dZ = self.to_operand(dZ_fp)
            self.grads[f"W{l}"] = self.to_fp(gemm(dZ, self.stash[f"A{l-1}"], transR=True, mode=self.gemm_mode))
            self.grads[f"b{l}"] = rowsum(self.to_fp(self.operand_value(dZ)))
            if l > 1:
                dA = self.to_fp(gemm(self.weight(f"W{l}"), dZ, transL=True, mode=self.gemm_mode))
                dZ_fp = relu_bwd(dA, self.stash[f"mask{l-1}"])
        return self.grads

    def sgd(self, eta):
        for name, g in self.grads.items():
            if self.mode == 1:
                self.store[name] = self.store[name] - eta * g
            elif self.mode == 2:
                self.store[name] = (self.store[name] - np.float32(eta) * g).astype(np.float32)
            else:
                new = bf16_to_f32(self.store[name]) - np.float32(eta) * g.astype(np.float32)
                if self.mode == 3:
                    self.store[name] = f32_to_bf16_rne(new)
                else:
                    self.store[name] = self.sr.round(new)

    def step(self, X, T, eta):
        out = self.forward(X)
        loss = mse_loss(out, T)
        self.backward(T)
        self.sgd(eta)
        return loss

    def weights_fp64(self):
        out = {}
        for k, v in self.store.items():
            out[k] = bf16_to_f32(v).astype(np.float64) if v.dtype == np.uint16 else v.astype(np.float64)
        return out


# ============================================================ Part 6
def config_a_data(n_samples=64, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.choice([0.0, 1.0], size=(8, n_samples))
    return X, X.copy()


def train(sizes, X, T, mode, eta, batch, epochs, seed=0):
    net = MLP(sizes, mode, seed)
    losses = []
    n = X.shape[1]
    for _ in range(epochs):
        for s in range(0, n - batch + 1, batch):
            losses.append(net.step(X[:, s:s + batch], T[:, s:s + batch], eta))
    return net, losses


if __name__ == "__main__":
    X, T = config_a_data()
    for mode in (1, 2):
        net, losses = train([8, 12, 8], X, T, mode, eta=0.05, batch=4, epochs=20)
        print(mode, losses[0], losses[-1])
