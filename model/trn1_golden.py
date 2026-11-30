"""TRN-1 golden model: one full MLP training step, bit-exact to the hardware.

Assignment scaffold. Fill in every block marked TODO. Each TODO raises
NotImplementedError until you replace it, and check_trn1_golden.py reports
those as TODO rather than FAIL, so you can work one part at a time.

Lines starting with "THINK:" are questions to answer in README.md before or
while you write the code. They are the actual point of the assignment.

Conventions used everywhere in this file:
  - BF16 values are np.uint16 bit patterns. Never use a float type for BF16.
  - FP32 values are np.float32 (view as np.uint32 when you need the bits).
  - Matrices are (features x batch): each COLUMN is one sample, as in the spec.
  - The array is ARRAY_N x ARRAY_N output-stationary. One pass streams
    K_CHUNK reduction steps through it.

Put this file next to golden_bitexact.py (the repo's model/ folder).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_bitexact import mac  # noqa: E402  (one PE step, bit-exact to the RTL)

ARRAY_N = 4      # sa_pkg::N
K_CHUNK = 16     # sa_pkg::K, reduction steps per pass
LFSR_TAPS = 0xB400   # Galois taps for x^16 + x^14 + x^13 + x^11 + 1


# ============================================================================
# Part 1: BF16 <-> FP32 bit manipulation
# ============================================================================
# Given: reinterpret helpers. No arithmetic happens here, only a change of view.
def f32_bits(x):
    """float32 array -> uint32 array with the same bits."""
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def bits_f32(u):
    """uint32 array -> float32 array with the same bits."""
    return np.asarray(u, dtype=np.uint32).view(np.float32)


def bf16_to_f32(b):
    """BF16 bits (uint16 array) -> float32 array.

    Must match the RTL's input handling: subnormal BF16 inputs read as zero
    (keep the sign). Inf and NaN pass through.
    """
    # TODO 1.1
    # THINK 1.1: Where do the 16 BF16 bits go inside the 32 FP32 bits, and why
    #   is this conversion always exact? Which exponent value marks a subnormal?
    raise NotImplementedError("TODO 1.1 bf16_to_f32")


def f32_to_bf16_trunc(x):
    """float32 array -> BF16 bits by truncation (round toward zero).

    NaN must come out as the canonical 0x7FC0. Results that would be BF16
    subnormals flush to zero (keep the sign).
    """
    # TODO 1.2
    # THINK 1.2: Why can plain truncation turn a NaN into an Inf? Which NaN
    #   payloads does that happen for?
    raise NotImplementedError("TODO 1.2 f32_to_bf16_trunc")


def f32_to_bf16_rne(x):
    """float32 array -> BF16 bits, round to nearest, ties to even.

    Same NaN and subnormal rules as truncation. Values that round past the
    largest finite BF16 become Inf.
    """
    # TODO 1.3
    # Hint: treat the FP32 bits as an integer. Rounding is "add something,
    #   then truncate". What you add depends on the bit that will become the
    #   BF16 LSB. Watch for uint32 overflow when you add (work in uint64).
    # THINK 1.3: Why does a carry out of the mantissa into the exponent give the
    #   correct answer, with no special case? What happens at 0x7F7FFFFF?
    raise NotImplementedError("TODO 1.3 f32_to_bf16_rne")


# ============================================================================
# Part 2: the array as a GEMM engine
# ============================================================================
class Stats:
    """Counts what the hardware would do. Your utilization numbers come from here."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.passes = 0        # K_CHUNK-long passes through the array
        self.tiles = 0         # ARRAY_N x ARRAY_N output tiles produced
        self.cycles = 0        # estimated clock cycles
        self.useful_macs = 0   # M * N * K of the unpadded problem


STATS = Stats()


def pass_cycles(k):
    """Clock cycles for one pass of k reduction steps, start to back in IDLE.

    Derive this from rtl/attention_optimized/controller.sv, not from the spec
    doc. Count every state: LOAD, COMPUTE, DRAIN, and the cycle in IDLE.
    """
    # TODO 2.1
    # THINK 2.1: Which of these cycles do useful multiplies? For a 4x4 array
    #   with k=16, what fraction of PE-cycles are useful? What about k=4?
    raise NotImplementedError("TODO 2.1 pass_cycles")


def run_pass(L_tile, R_tile, acc):
    """One pass through the array: acc[i, j] += sum_k L_tile[i, k] * R_tile[k, j].

    L_tile: ARRAY_N x K_CHUNK uint16 (west edge, row i of the array)
    R_tile: K_CHUNK x ARRAY_N uint16 (north edge, column j of the array)
    acc:    ARRAY_N x ARRAY_N uint32 FP32 bits, updated in place and returned

    Use mac(a, b, acc) from golden_bitexact for every multiply-add. It takes and
    returns Python ints (cast numpy scalars with int()).
    """
    # TODO 2.2
    # THINK 2.2: In what order does PE(i, j) see the k values? Does the skew
    #   change that order, or only when each product arrives? Why is order the
    #   only thing that matters for bit-exactness here?
    raise NotImplementedError("TODO 2.2 run_pass")


def _pad(X, rows, cols):
    """Zero-pad a 2-D array up to rows x cols (given)."""
    out = np.zeros((rows, cols), dtype=X.dtype)
    out[:X.shape[0], :X.shape[1]] = X
    return out


def gemm(L, R, transL=False, transR=False, mode="bitexact"):
    """C = op(L) x op(R), where op() transposes when the flag is set.

    mode="bitexact": L and R are BF16 uint16. Returns float32 M x N, built
        exactly the way the hardware will build it (see TODO 2.3).
    mode="fast":     L and R are BF16 uint16. Plain float32 numpy matmul. Not
        bit-exact; use it to iterate quickly while you debug training.
    mode="ref":      L and R are float64. Plain float64 matmul. This is
        precision mode 1, the "is my math right" reference.
    """
    L = np.asarray(L)
    R = np.asarray(R)
    # In hardware, a transpose is only a change in how the address generator
    # reads the buffer. Here it is just .T. (given)
    if transL:
        L = L.T
    if transR:
        R = R.T
    M, K = L.shape
    K2, N = R.shape
    assert K == K2, f"inner dimensions differ: {L.shape} x {R.shape}"

    if mode == "ref":
        return L.astype(np.float64) @ R.astype(np.float64)
    if mode == "fast":
        return bf16_to_f32(L) @ bf16_to_f32(R)

    # TODO 2.3: the bit-exact tiled GEMM.
    #   1. Pad M and N up to multiples of ARRAY_N, and K up to a multiple of
    #      K_CHUNK, with zeros (use _pad).
    #   2. For each ARRAY_N x ARRAY_N output tile:
    #        start the accumulator at zero, then run one pass per K_CHUNK slice
    #        of K, carrying the SAME accumulator from pass to pass.
    #   3. Update STATS (passes, tiles, cycles via pass_cycles, useful_macs).
    #   4. Return the M x N corner as float32 (bits_f32 on the uint32 bits).
    #
    # THINK 2.3a: Why is zero padding free and exact on this PE? (Look at the
    #   skip logic in processing_element.sv.)
    # THINK 2.3b: Carrying the accumulator across passes is NOT what the RTL
    #   does today: the controller clears it in IDLE. What would you have to
    #   add to the PE and controller? If you instead summed partial tiles
    #   outside the array, how would the result differ, and which choice
    #   does the golden model need to commit to?
    # THINK 2.3c: For the three training GEMMs of Config B, what are M, N, K,
    #   how many tiles and passes does each take, and what is the utilization?
    raise NotImplementedError("TODO 2.3 gemm (bitexact)")


# ============================================================================
# Part 3: vector unit ops (FP32, elementwise)
# ============================================================================
# These run on the vector unit, not the array. All inputs are float32 (or
# float64 in mode 1); keep the input dtype on the way out.

def bias_add(Z, b):
    """Add bias vector b (length M) to every column of Z (M x B)."""
    # TODO 3.1
    raise NotImplementedError("TODO 3.1 bias_add")


def relu(Z):
    """Return (max(Z, 0), mask) where mask is a bool array, True where Z > 0."""
    # TODO 3.2
    # THINK 3.2: Why store a 1-bit mask instead of keeping Z for the backward pass?
    raise NotImplementedError("TODO 3.2 relu")


def relu_bwd(dA, mask):
    """dZ = dA where mask is True, else 0."""
    # TODO 3.3
    raise NotImplementedError("TODO 3.3 relu_bwd")


def loss_mse_grad(out, target):
    """Output-layer gradient for MSE, with the 1/B folded into the learning rate."""
    # TODO 3.4
    # THINK 3.4: Write the loss as an equation. Where did the 1/B go, and what
    #   does folding it into eta save in hardware?
    raise NotImplementedError("TODO 3.4 loss_mse_grad")


def rowsum(dZ):
    """Bias gradient: sum over the batch (columns) for each row.

    The hardware adds one column per step, column 0 first, in the input dtype.
    np.sum does NOT promise that order. Write the loop.
    """
    # TODO 3.5
    # THINK 3.5: Give a 4-element example where two summation orders give
    #   different FP32 answers.
    raise NotImplementedError("TODO 3.5 rowsum")


def mse_loss(out, target):
    """Scalar loss for logging: mean over the batch of 0.5 * sum of squares (given)."""
    d = np.asarray(out, np.float64) - np.asarray(target, np.float64)
    return float(np.mean(np.sum(d * d, axis=0)) / 2)


# ============================================================================
# Part 4: stochastic rounding
# ============================================================================
class LFSR16:
    """16-bit Galois LFSR. One instance per vector-unit lane."""

    def __init__(self, seed):
        assert seed & 0xFFFF, "an LFSR seeded with 0 stays at 0 forever"
        self.state = seed & 0xFFFF

    def next(self):
        """Advance one step and return the new 16-bit state."""
        # TODO 4.1: shift right by one; if the bit shifted out was 1, XOR the
        #   state with LFSR_TAPS.
        # THINK 4.1: Why is the period 65535 and not 65536? Consecutive outputs
        #   share 15 bits. Why is that a problem for SR, and what would you try?
        raise NotImplementedError("TODO 4.1 LFSR16.next")


def f32_to_bf16_sr(x, r):
    """Stochastically round one float32 x to BF16 bits using 16 random bits r.

    Rules from the spec:
      - NaN -> 0x7FC0. Inf -> its own upper 16 bits.
      - Otherwise add r to the low 16 bits of the MAGNITUDE and keep the top 16.
      - If that overflows to an all-ones exponent, saturate to the largest
        finite BF16 of the same sign (0x7F7F / 0xFF7F).
      - Subnormal results flush to zero (keep the sign).
    """
    # TODO 4.2
    # THINK 4.2: Prove that the expected value of the result equals x.
    #   Why add r to the magnitude rather than to the signed bit pattern?
    raise NotImplementedError("TODO 4.2 f32_to_bf16_sr")


class SRUnit:
    """The vector unit's SR path: one LFSR per lane, lanes take elements in turn (given)."""

    def __init__(self, lanes=8, seed=0xACE1):
        self.lanes = [LFSR16((seed + 0x1111 * i) & 0xFFFF or 1) for i in range(lanes)]

    def round(self, x):
        x = np.asarray(x, dtype=np.float32)
        flat = x.reshape(-1)
        out = np.empty(flat.shape, dtype=np.uint16)
        for idx, v in enumerate(flat):
            out[idx] = f32_to_bf16_sr(v, self.lanes[idx % len(self.lanes)].next())
        return out.reshape(x.shape)
    # THINK 4.3: The RTL must hand elements to lanes in this exact order and
    #   seed the LFSRs the same way, or mode 4 will not be bit-exact. Write
    #   that down as a hardware requirement.


# ============================================================================
# Part 5: the training step
# ============================================================================
#   mode 1  reference   everything float64, no rounding (gemm mode "ref")
#   mode 2  mixed       FP32 master weights, BF16 copy for GEMMs (RNE)
#   mode 3  bf16_rne    weights live in BF16, update rounded RNE
#   mode 4  bf16_sr     weights live in BF16, update rounded SR
MODES = {1: "reference", 2: "mixed", 3: "bf16_rne", 4: "bf16_sr"}


class MLP:
    """Fully connected net, ReLU hidden layers, linear output, MSE loss, SGD."""

    def __init__(self, sizes, mode, seed=0):
        # Given: He-normal init in float64, then stored in the mode's format.
        self.mode = mode
        self.L = len(sizes) - 1
        rng = np.random.default_rng(seed)
        params = {}
        for l in range(1, len(sizes)):
            params[f"W{l}"] = rng.normal(0, np.sqrt(2.0 / sizes[l - 1]), size=(sizes[l], sizes[l - 1]))
            params[f"b{l}"] = np.zeros(sizes[l])
        if mode == 1:
            self.store = {k: v.astype(np.float64) for k, v in params.items()}
        elif mode == 2:
            self.store = {k: v.astype(np.float32) for k, v in params.items()}
        else:
            self.store = {k: f32_to_bf16_rne(v.astype(np.float32)) for k, v in params.items()}
        self.sr = SRUnit()
        self.gemm_mode = "ref" if mode == 1 else "bitexact"

    # ---- format helpers (given) -------------------------------------------
    def to_operand(self, x):
        """Value headed into the array: float64 in mode 1, else BF16 bits (RNE)."""
        if self.mode == 1:
            return np.asarray(x, dtype=np.float64)
        return f32_to_bf16_rne(np.asarray(x, dtype=np.float32))

    def to_fp(self, x):
        """Value in the vector unit: float64 in mode 1, else float32."""
        return np.asarray(x, dtype=np.float64 if self.mode == 1 else np.float32)

    def operand_value(self, op):
        """Numeric value of an array operand (undo to_operand's format)."""
        return op if self.mode == 1 else bf16_to_f32(op)

    def bias(self, name):
        """Bias as the vector unit sees it."""
        s = self.store[name]
        return bf16_to_f32(s) if s.dtype == np.uint16 else s

    def weights_fp64(self):
        """All stored params as float64, for plots and checks."""
        return {k: (bf16_to_f32(v) if v.dtype == np.uint16 else v).astype(np.float64)
                for k, v in self.store.items()}

    # ---- your code --------------------------------------------------------
    def weight(self, name):
        """The weight matrix exactly as the array will receive it, per mode."""
        # TODO 5.1
        # THINK 5.1: In mode 2, when does the BF16 copy get made, and how many
        #   bytes does keeping both copies cost for Config B?
        raise NotImplementedError("TODO 5.1 MLP.weight")

    def forward(self, X):
        """Run the forward pass on X (inputs x B). Returns the output-layer Z (float).

        Fill self.stash with whatever backward needs:
          "A0" = X as an array operand, "A{l}" = hidden activations as operands,
          "mask{l}" = ReLU masks. Save the output in self.out.
        Instruction order per layer: GEMM, BIAS_ADD, then RELU unless last layer.
        """
        # TODO 5.2
        # THINK 5.2: List every tensor you stash and its format. Which of them
        #   would activation checkpointing let you drop?
        raise NotImplementedError("TODO 5.2 MLP.forward")

    def backward(self, T):
        """Compute self.grads["W{l}"] and self.grads["b{l}"] for every layer.

        Order (spec, "One training step"): LOSS_MSE, then for l = L..1:
          dW_l = dZ_l x A_{l-1}^T      (transR)
          db_l = rowsum(dZ_l)
          dA_{l-1} = W_l^T x dZ_l      (transL), skipped for l = 1
          dZ_{l-1} = relu_bwd(dA_{l-1}, mask_{l-1})
        dZ goes into the array, so convert it with to_operand first. Use the
        same converted dZ for db, so db and dW see identical values.
        Returns self.grads.
        """
        # TODO 5.3
        # THINK 5.3: For each GEMM, which operand is read transposed, and which
        #   buffer would that read hit column-major in hardware?
        # THINK 5.4: Why is dA_0 never computed? How many MACs does that save
        #   in Config B?
        raise NotImplementedError("TODO 5.3 MLP.backward")

    def sgd(self, eta):
        """Apply W -= eta * grad to every param, in the format the mode dictates.

        mode 1: float64. mode 2: float32 master.
        modes 3 and 4: read BF16 -> float32, update in float32, round back to
        BF16 with RNE (mode 3) or self.sr.round (mode 4).
        """
        # TODO 5.5
        # THINK 5.5: With a weight of 1.0 in BF16, what is the smallest update
        #   that survives RNE? What fraction of updates would survive SR?
        raise NotImplementedError("TODO 5.5 MLP.sgd")

    def step(self, X, T, eta):
        """One full training step (given). Returns the loss before the update."""
        out = self.forward(X)
        loss = mse_loss(out, T)
        self.backward(T)
        self.sgd(eta)
        return loss


# ============================================================================
# Part 6: training runs and experiments
# ============================================================================
def config_a_data(n_samples=64, seed=1):
    """Config A: autoencoder on random 8-bit 0/1 patterns. Returns (X, T), 8 x n (given)."""
    rng = np.random.default_rng(seed)
    X = rng.choice([0.0, 1.0], size=(8, n_samples))
    return X, X.copy()


def config_b_data(seed=0):
    """Config B: sklearn 8x8 digits, 64 x n inputs scaled to [0, 1], one-hot 10 x n targets.

    Returns (X_train, T_train, X_test, y_test).
    """
    # TODO 6.1 (needs scikit-learn). Hold out about 20% for test, shuffled with seed.
    raise NotImplementedError("TODO 6.1 config_b_data")


def train(sizes, X, T, mode, eta, batch, epochs, seed=0):
    """Train for some epochs over (X, T) in order, minibatches of `batch` columns.

    Returns (net, list of per-step losses). Drop a final partial batch.
    """
    # TODO 6.2
    raise NotImplementedError("TODO 6.2 train")


if __name__ == "__main__":
    # A first smoke test once Parts 1-6.2 pass. Mode 2 should track mode 1.
    X, T = config_a_data()
    for mode in (1, 2):
        net, losses = train([8, 12, 8], X, T, mode=mode, eta=0.05, batch=4, epochs=20)
        print(f"mode {mode} ({MODES[mode]}): loss {losses[0]:.3f} -> {losses[-1]:.3f}")
