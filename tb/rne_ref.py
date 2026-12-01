"""Exact reference for the TRN-1 datapath with RNE accumulation.

Uses Fractions, so every result is the mathematically exact sum rounded once.
Semantics match rtl/fp32_add.sv + rtl/bf16_mul.sv + the PE skip rule:
  - inputs with exponent 0 are zero (flush to zero)
  - FP32 add: round to nearest, ties to even; results below 2^-126 flush to +0;
    results at or past 2^128 go to Inf
  - NaN out is always 0x7FC00000; Inf + -Inf is NaN
  - BF16 x BF16 is exact in FP32 (flushed to signed zero if it underflows)
  - a product with an exact-zero BF16 operand is skipped (acc holds)
"""
from fractions import Fraction as F

NAN32 = 0x7FC00000
INF32 = 0x7F800000


def f32_value(x):
    e, m = (x >> 23) & 0xFF, x & 0x7FFFFF
    if e == 0xFF:
        return None
    if e == 0:
        return F(0)
    s = -1 if x >> 31 else 1
    return s * (1 + F(m, 1 << 23)) * F(2) ** (e - 127)


def bf16_value(x):
    e, m = (x >> 7) & 0xFF, x & 0x7F
    if e == 0xFF:
        return None
    if e == 0:
        return F(0)
    s = -1 if x >> 15 else 1
    return s * (1 + F(m, 128)) * F(2) ** (e - 127)


def round_rne(v):
    """Exact nonzero Fraction -> FP32 bits, RNE, FTZ, overflow to Inf. Exact zero -> +0."""
    if v == 0:
        return 0
    sign = 0x80000000 if v < 0 else 0
    v = abs(v)
    e = v.numerator.bit_length() - v.denominator.bit_length()
    while F(2) ** e > v:
        e -= 1
    while F(2) ** (e + 1) <= v:
        e += 1
    q = v / F(2) ** e * (1 << 23)          # in [2^23, 2^24)
    i = q.numerator // q.denominator
    frac = q - i
    if frac > F(1, 2) or (frac == F(1, 2) and (i & 1)):
        i += 1
    if i == 1 << 24:
        i >>= 1
        e += 1
    if e > 127:
        return sign | INF32
    if e < -126:
        return 0
    return sign | ((e + 127) << 23) | (i - (1 << 23))


def fp32_add(a, b):
    """Bit-level model of rtl/fp32_add.sv."""
    ea, eb = (a >> 23) & 0xFF, (b >> 23) & 0xFF
    a_nan = ea == 0xFF and (a & 0x7FFFFF) != 0
    b_nan = eb == 0xFF and (b & 0x7FFFFF) != 0
    a_inf = ea == 0xFF and (a & 0x7FFFFF) == 0
    b_inf = eb == 0xFF and (b & 0x7FFFFF) == 0
    if a_nan or b_nan or (a_inf and b_inf and (a >> 31) != (b >> 31)):
        return NAN32
    if a_inf:
        return a
    if b_inf:
        return b
    if ea == 0 and eb == 0:
        return (a & b) & 0x80000000
    if ea == 0:
        return b
    if eb == 0:
        return a
    return round_rne(f32_value(a) + f32_value(b))


def bf16_mul(a, b):
    """Bit-level model of rtl/bf16_mul.sv."""
    sign = ((a ^ b) & 0x8000) << 16
    va, vb = bf16_value(a), bf16_value(b)
    a_nan = (a & 0x7F80) == 0x7F80 and (a & 0x7F)
    b_nan = (b & 0x7F80) == 0x7F80 and (b & 0x7F)
    a_zero, b_zero = (a & 0x7F80) == 0, (b & 0x7F80) == 0
    if a_nan or b_nan or (va is None and b_zero) or (vb is None and a_zero):
        return NAN32
    if va is None or vb is None:
        return sign | INF32
    if a_zero or b_zero:
        return sign
    p = abs(va * vb)                         # exact: 16-bit mantissa product fits
    r = round_rne(p)
    if r == 0:
        return sign
    return sign | r


def mac(a, b, acc):
    """One PE step: skip on an exact-zero operand, else acc = fp32_add(a*b, acc)."""
    if (a & 0x7FFF) == 0 or (b & 0x7FFF) == 0:
        return acc
    return fp32_add(bf16_mul(a, b), acc)


def gemm_tile(A, B):
    """A is N x K, B is K x N (BF16 bits). C[i][j] accumulates k = 0..K-1 in order from +0."""
    n, k = len(A), len(A[0])
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            acc = 0
            for kk in range(k):
                acc = mac(A[i][kk], B[kk][j], acc)
            C[i][j] = acc
    return C
