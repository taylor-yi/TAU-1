# TRN-1 Assignment 1: The Golden Model

**Goal.** Write a Python model of one full TRN-1 training step (forward pass, backward pass and SGD update) that matches your hardware bit for bit. Then use it to train a small network in all four precision modes.

This model becomes the specification. The rest of the project is building RTL that agrees with it. Any choice you make here is a hardware choice, so write each one down.

**What you hand in:** a working `trn1_golden.py`, a full pass of `check_trn1_golden.py`, and your answers to the questions in this file.

---

## Setup

1. Copy `trn1_golden.py` and `check_trn1_golden.py` into `model/` in BF16-Systolic-Array-V2. They import `golden_bitexact.py` from that folder.
2. You need NumPy. Part 6.1 also needs scikit-learn, and the bonus parts need PyTorch and matplotlib.
3. Run `python3 model/check_trn1_golden.py`. Every check should report `TODO` to begin with. To check only some parts, pass their numbers, e.g. `python3 model/check_trn1_golden.py 1 2`.

**Rules for yourself:**
- Do the parts in order, because each one depends on the ones before it.
- Answer the THINK questions for a part before you write its code. Each question is repeated next to the TODO it belongs to.
- When a check fails, read its message first. It tells you which value was wrong and where.
- Passing the checks shows your model is self-consistent. It does not prove the model matches the RTL. Proving that is Assignment 2, where you generate vectors and run them in Verilator.

---

## Decision 0: what are you modeling? (answer before Part 1)

Your repo's `fp32_add` rounds toward zero (RTZ). The TRN-1 spec says the accumulators round to nearest, ties to even (RNE). This assignment uses `golden_bitexact.mac`, which is RTZ because it was built to match your current RTL.

> **Q0.1** Keep RTZ, or switch the hardware to RNE? Give one argument for each choice. Here is a hint: RTZ always rounds toward zero, so in a long accumulation with mixed signs, what does that do to the error? And how could that confuse the Part 6 experiment, where you want to show that *rounding* causes the stall?
>
> *Your answer:*

> **Q0.2** In `gemm`, the model keeps one FP32 accumulator per output tile across every K_CHUNK pass. Your current controller clears it in IDLE. Is the model describing hardware you will build, or the hardware you have now? Write down what you will change in RTL. This is THINK 2.3b.
>
> *Your answer:*

---

## Part 1: BF16 at the bit level (TODO 1.1 to 1.3)

Write three conversions, using integer operations on bit patterns only. `float → float` tricks are not allowed. When the hardware is built, it will do the same integer operations.

> **Q1.1** Where do the 16 BF16 bits sit inside the 32 FP32 bits? Why is converting BF16 to FP32 always exact? Which exponent value marks a subnormal?
>
> *Your answer:* They sit on the far left side of the register. bits 31:16.

> **Q1.2** Why can plain truncation turn a NaN into an Inf? Which NaN payloads does that happen for?
>
> *Your answer:* Because infinity is an all 1s exp and an all 0s mantissa. NaN is all 1s exp and anything but all 0s in mantissa. If the first bits of the mantissa are 0 and there are 1s in the lower part getting truncated than NaN will turn into infinity.

> **Q1.3** Rounding to nearest-even is "add something, then truncate". What is the something? Why does a carry out of the mantissa into the exponent give the correct result with no special case? What happens to `0x7F7FFFFF`?
>
> *Your answer:* Because an overflow from the mantissa means it needs be normalized by a power of 2 and overflowing into the exponent does the same thing

Checkpoint: `python3 model/check_trn1_golden.py 1` reports 5 PASS.

---

## Part 2: the array as a GEMM engine (TODO 2.1 to 2.3)

You will model the 4x4 output-stationary array with K = 16:

- `pass_cycles`: cycles for one pass. Derive it from `controller.sv`, not from the spec.
- `run_pass`: one 4x4 tile receives 16 more multiply-adds per PE, in the same order the hardware uses.
- `gemm`: pads the problem, splits it into 4x4 output tiles, and runs K in 16-step passes.

Transposes are already done for you, with `.T`. In hardware, a transpose only changes the read address, and you will build that in Assignment 3.

> **Q2.1** Write out the cycle count for one pass, state by state. With k = 16, what fraction of PE-cycles do useful work? What is the fraction with k = 4?
>
> *Your answer:*

> **Q2.2** In what order does PE(i, j) see the k values? Does the input skew change that order, or only the time at which each product arrives?
>
> *Your answer:*

> **Q2.3a** Why is zero padding free *and* exact on this PE? (Look at `skip` in `processing_element.sv`.)
>
> *Your answer:*

> **Q2.3b** See Q0.2. Suppose you added the partial tiles outside the array instead of carrying the accumulator through it. Would the results be different? Which design does your golden model commit to?
>
> *Your answer:*

> **Q2.3c** Fill in this table for Config B (64-32-10, B = 16) using your `pass_cycles`:
>
> | GEMM | M x N | K | Tiles | Passes | Cycles | Useful MACs | Utilization |
> |---|---|---|---|---|---|---|---|
> | Forward L1: W1·X | | | | | | | |
> | Forward L2: W2·A1 | | | | | | | |
> | Input grad L2: W2ᵀ·dZ2 | | | | | | | |
> | Weight grad L2: dZ2·A1ᵀ | | | | | | | |
> | Weight grad L1: dZ1·Xᵀ | | | | | | | |
> | **Total** | | | | | | | |
>
> Then check your table against `STATS` after running one real Config B step.

Checkpoint: `check ... 2` reports 5 PASS. The bit-exact checks call `golden_bitexact.dot_fp32` on the whole K at once, so they pass only when your tiling keeps the hardware's accumulation order.

---

## Part 3: the vector unit (TODO 3.1 to 3.5)

These are the elementwise ops: bias add, ReLU, ReLU backward, the MSE gradient, and the row sum for the bias gradient.

> **Q3.2** Why does the hardware store a 1-bit mask for the backward pass instead of keeping Z?
>
> *Your answer:*

> **Q3.4** Write the loss as an equation and take its derivative with respect to the output. Where did the 1/B go? What does folding it into η save in hardware?
>
> *Your answer:*

> **Q3.5** Give a 4-element example where two summation orders give different FP32 answers. Why does that mean `rowsum` cannot use `np.sum`?
>
> *Your answer:*

Checkpoint: `check ... 3` reports 2 PASS.

---

## Part 4: stochastic rounding (TODO 4.1 to 4.2)

You will build a 16-bit Galois LFSR and the FP32→BF16 stochastic rounding (SR) cast from the spec. `SRUnit` hands out elements to the lanes and is already written.

> **Q4.1** Why is the LFSR's period 65535 and not 65536? Consecutive outputs share 15 bits. Why does that hurt SR, and what would you try instead?
>
> *Your answer:*

> **Q4.2** Prove that the expected value of the SR result equals x. Why is r added to the *magnitude* and not to the signed bit pattern?
>
> *Your answer:*

> **Q4.3** For mode 4 to be bit-exact, what must the RTL copy exactly from `SRUnit`? List every requirement: lane order, seeds, and when each LFSR advances.
>
> *Your answer:*

Checkpoint: `check ... 4` reports 4 PASS. The unbiasedness check is statistical. If it fails, look at the mean error it prints.

---

## Part 5: the training step (TODO 5.1 to 5.5)

These TODOs are `weight`, `forward`, `backward` and `sgd` on the `MLP` class. The helpers that convert between formats (`to_operand`, `to_fp`, `operand_value`, `bias`) are already written. Read them first, because they encode the format rules for each precision mode.

| Mode | Weights stored as | Update |
|---|---|---|
| 1 reference | float64 | float64, no rounding |
| 2 mixed | FP32 master, BF16 copy for GEMMs | FP32 |
| 3 bf16_rne | BF16 | FP32 math, RNE back to BF16 |
| 4 bf16_sr | BF16 | FP32 math, SR back to BF16 |

> **Q5.1** In mode 2, when is the BF16 copy of W made? How many bytes does keeping both copies cost for Config B?
>
> *Your answer:*

> **Q5.2** List every tensor you stash during forward, with its shape and format for Config B. Which ones would activation checkpointing let you drop?
>
> *Your answer:*

> **Q5.3** For each of the three backward GEMMs in Config B, which operand is read transposed, and which buffer would that read hit column-major?
>
> *Your answer:*

> **Q5.4** Why is dA₀ never computed? How many MACs does skipping it save in Config B?
>
> *Your answer:*

> **Q5.5** A BF16 weight equals 1.0. What is the smallest update that survives RNE? With SR, how often does an update half that size get through?
>
> *Your answer:*

Checkpoint: `check ... 5` reports 3 PASS. The backward check compares mode 1 against finite differences. If it fails, the bug is in your math, not your rounding.

---

## Part 6: train it (TODO 6.1 to 6.2, then experiments)

Write `train` and `config_b_data`. Then run these, and save your plots and numbers in `results/`:

1. **Smoke test.** Run `python3 model/trn1_golden.py`. Mode 2 should track mode 1 on Config A.
2. **All four modes on Config A.** Plot loss against step for each mode on one figure.
3. **Swamping sweep (the headline figure).** Use Config B, modes 2, 3 and 4, and η from 0.1 down to 1e-4 (log spaced). Plot final test accuracy against η. You should see mode 3 fall off first. If the effect is weak, train longer before deciding it isn't there.
4. **Utilization.** Using `STATS`, report the cycles per training step and the utilization for each GEMM type on Config B. Compare the numbers with your Q2.3c table.

> **Q6.1** At what η does mode 3 visibly stall? Explain that η using your Q5.5 answer and the typical size of a weight in your trained network.
>
> *Your answer:*

> **Q6.2** Which GEMM has the worst utilization, and why? Name two ways to fix it.
>
> *Your answer:*

Checkpoint: `check ... 6` reports 1 PASS, and the four figures exist.

---

## Bonus (optional)

- **B1. Speed.** The bit-exact path uses Python `Fraction`s and runs a few thousand MACs per second. Write a vectorized NumPy RTZ accumulate that stays bit-exact against `mac`.
- **B2. PyTorch reference.** Train Config B in PyTorch with FP32. Set your tolerance first, for example mode 2 within 1 percentage point of test accuracy. Then report whether your model meets it.
- **B3. Better random bits.** Replace the per-lane LFSR16 with a 32-bit xorshift that uses 16 bits per draw. Does mode 4 improve at small η?
- **B4. Vectors for Assignment 2.** Write `gen_vectors_trn1.py` to dump one Config A training step (all inputs, every buffer after every instruction) as hex files the testbench can `$readmemh`.

---

## What comes next

- **Assignment 2:** RTL change for multi-pass accumulation (Q0.2), with K = 64 vectors from your `gemm`.
- **Assignment 3:** GEMM wrapper, with address generators, transpose bits and buffers.
- **Assignment 4:** vector unit and SR in RTL, then the sequencer, then a full Config A step checked against this model.
