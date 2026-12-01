"""Writes tb/vectors/fp32_add_rne.txt: one '<a> <b> <expected>' hex line per test."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rne_ref import fp32_add  # noqa: E402

# (a, b, what it exercises). Expected values come from rne_ref, not from this table.
DIRECTED = [
    (0x3F800000, 0x33800000, "1 + 2^-24: exact tie, LSB even -> round down"),
    (0x3F800001, 0x33800000, "(1+ulp) + 2^-24: exact tie, LSB odd -> round up"),
    (0x3F800000, 0x33800001, "just above a tie -> round up"),
    (0x3F800000, 0x337FFFFF, "just below a tie -> round down"),
    (0x3FFFFFFF, 0x34000000, "rounding carries out of the mantissa -> exp + 1"),
    (0x3FFFFFFF, 0x33800000, "tie on all-ones mantissa, LSB odd -> carry to 4.0"),
    (0x7F7FFFFF, 0x73800000, "max float + half ulp (tie, odd) -> Inf"),
    (0x7F7FFFFF, 0x737FFFFF, "max float + just under half ulp -> stays max"),
    (0x7F000000, 0x7F000000, "overflow before rounding -> Inf"),
    (0xFF7FFFFF, 0xF3800000, "negative overflow by rounding -> -Inf"),
    (0x3F800000, 0xBF800000, "exact cancellation -> +0"),
    (0xBF800000, 0x3F800000, "exact cancellation, other order -> +0"),
    (0x3F800001, 0xBF800000, "massive cancellation, big left shift"),
    (0x40000000, 0xBFFFFFFF, "subtraction needing a 1-bit left shift with GRS"),
    (0x4B800000, 0xBF800001, "subtraction where sticky borrows"),
    (0x3F800000, 0x0D800000, "addend shifted past all GRS bits (sticky only)"),
    (0xBF800000, 0x0D800000, "far-shift sticky with opposite sign"),
    (0x00800001, 0x80800000, "result below min normal -> flush to +0"),
    (0x00800000, 0x00800000, "min normal + min normal"),
    (0x00FFFFFF, 0x80800000, "result lands in the subnormal range -> flush"),
    (0x00000000, 0x3F800000, "+0 + x -> x"),
    (0x80000000, 0x80000000, "-0 + -0 -> -0"),
    (0x80000000, 0x00000000, "-0 + +0 -> +0"),
    (0x00000123, 0x3F800000, "subnormal input treated as zero"),
    (0x7F800000, 0x3F800000, "+Inf + x -> +Inf"),
    (0x3F800000, 0xFF800000, "x + -Inf -> -Inf"),
    (0x7F800000, 0xFF800000, "+Inf + -Inf -> NaN"),
    (0x7FC00001, 0x3F800000, "NaN in -> canonical NaN"),
]


def rand_normal(rng, elo=1, ehi=254):
    return rng.getrandbits(1) << 31 | rng.randint(elo, ehi) << 23 | rng.getrandbits(23)


def main(path, n_random=20000, seed=1):
    rng = random.Random(seed)
    pairs = [(a, b) for a, b, _ in DIRECTED]
    for _ in range(n_random):                       # anything
        pairs.append((rand_normal(rng), rand_normal(rng)))
    for _ in range(n_random):                       # close exponents: rounding + cancellation
        a = rand_normal(rng)
        e = max(1, ((a >> 23) & 0xFF) - rng.randint(0, 30))
        pairs.append((a, rng.getrandbits(1) << 31 | e << 23 | rng.getrandbits(23)))
    for _ in range(n_random // 4):                  # near the bottom (FTZ)
        pairs.append((rand_normal(rng, 1, 4), rand_normal(rng, 1, 4)))
    for _ in range(n_random // 4):                  # near the top (overflow)
        pairs.append((rand_normal(rng, 250, 254), rand_normal(rng, 250, 254)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for a, b in pairs:
            f.write(f"{a:08x} {b:08x} {fp32_add(a, b):08x}\n")
    print(f"wrote {len(pairs)} vectors ({len(DIRECTED)} directed) to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vectors/fp32_add_rne.txt")
