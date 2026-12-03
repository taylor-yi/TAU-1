# TRN-1 study guide

Started 2026-12-03. This is a living file: add to it as we drill each module.

Where you stand right now:

- **Systolic array:** solid. Short refresher below, mostly so the engine section has something to point at.
- **gemm_engine:** the module to drill. It looks big (343 lines), but it is five or six small, boring pieces stacked on top of each other. Learn each piece alone, then learn the two signals that tie them together (`rd_fire` and `state`).

Every signal name below is the one in `rtl/gemm_engine.sv`.

---

## 0. Where the engine sits

```
            command (l_base, r_base, c_base, M, N, K)
                         |
                         v
 operand buffer --> [ gemm_engine ] --> result buffer
 (2 read ports,      |          ^      (1 write port,
  64-bit words,      | a/b_flat | out_row   128-bit words)
  1-cycle latency)   v          |
                [ systolic_array_top ]
```

The engine does one job: run one command `C = L x R` of any size by cutting it into 4x4 output tiles and feeding each tile through the array. It never knows about transposes: a transpose is just a second copy of the matrix at a different base address, and the host picks which copy by choosing `cmd_l_base` / `cmd_r_base`.

Drill questions

1. Which three memories or modules does the engine talk to, and which direction does data flow on each?
2. Why does the engine not need a "transpose" input?

---

## 1. Systolic array refresher (short)

- 4x4 output-stationary PEs. One pass streams K = 16 values per row and column and leaves a 4x4 FP32 tile in the accumulators.
- Controller states: `IDLE -> LOAD (K+N-1 = 19) -> COMPUTE (N+1 = 5) -> [LOAD again for the next chunk] -> DRAIN (N = 4) -> IDLE`.
- `num_tiles` (the engine's `sa_num_tiles`) is how many extra 16-long chunks to accumulate before draining. Chunks - 1, so 0 means "one chunk".
- Drain gives one row per cycle on `out_row`, **bottom row first** (`out_row_idx` = 3, 2, 1, 0).
- So per tile the array needs `(T+1)*(16+2N) + N` cycles: each chunk is LOAD + COMPUTE = 19 + 5 = 24 = 16 + 2N, then one DRAIN of N.

---

## 2. The gemm_engine, piece by piece

The pieces, in the order data moves through them:

1. **Command latch**: remember the command and precompute sizes.
2. **Nested counters**: step inside a chunk, chunk inside a tile, tile inside the matrix.
3. **Address adders**: turn the counters into RAM addresses with adds only.
4. **Read/feed timing**: `rd_fire`, `kvalid`, `kvalid_q`, and the 1-cycle RAM latency.
5. **FSM**: decides when each counter is allowed to move.
6. **Drain writer, status and perf counters**: the outputs.

If you remember one sentence: **the FSM says what phase we are in, `rd_fire` says "one k-step happened", and everything else is a counter or an adder that reacts to those two.**

### 2.1 Command latch

**What it does.** On the accept cycle (`cmd_go = cmd_valid && cmd_ready && !cmd_bad`) it stores the three base addresses and K, and computes the sizes the rest of the engine needs.

| Register | Meaning | Formula in RTL |
|---|---|---|
| `l_base_q`, `r_base_q`, `c_base_q` | where L, R and C start | copied |
| `k_q` | real (unpadded) K, used by `kvalid` | copied |
| `mb_q` | Mb = ceil(M/4), tile rows | `(cmd_m + 3) >> 2` |
| `nb_q` | Nb = ceil(N/4), tile cols | `(cmd_n + 3) >> 2` |
| `kn_q` | Kn = K rounded up to a multiple of 4, operand block stride | `(cmd_k + 3) & ~3` |
| `mn_q` | Mn = M rounded up to a multiple of 4, result column-block stride | `(cmd_m + 3) & ~3` |
| `t_q` | T = ceil(K/16) - 1, goes straight out as `sa_num_tiles` | `(cmd_k - 1) >> 4` |

**Why it exists.** The command ports can change after the accept cycle. Everything after IDLE must read the `_q` copies, never `cmd_*`. And dividing once here means no divider anywhere else.

**Derivations.**

- **ceil(x/4) = (x+3) >> 2.** Write x = 4q + r with r in 0..3. If r = 0, x+3 = 4q+3, and >>2 gives q. If r is 1..3, x+3 = 4(q+1) + (r-1), and >>2 gives q+1. That is exactly ceil.
- **Round up to a multiple of 4 = (x+3) & ~3.** Same trick, but instead of shifting the low two bits away, clear them. So `(x+3) & ~3 = 4 * ceil(x/4)`.
- **T = (K-1) >> 4.** Write K-1 = 16a + b with b in 0..15. Then K is in 16a+1 .. 16a+16, which needs a+1 chunks, so T = chunks - 1 = a. K = 0 would break this (K-1 wraps), which is one reason `cmd_bad` rejects K = 0.

**The error check.** `cmd_bad` is K = 0, K > MAX_K (256), M = 0 or N = 0. A bad command is "accepted" for one cycle: `err` pulses, nothing is latched, the FSM stays in IDLE.

**Watch the cast.** `BLK_W'(x) >> 2` casts first and shifts second. `BLK_W` is 8 bits, so for M = 253..256, `cmd_m + 3` is 256..259, the cast drops bit 8, and `mb_q` comes out near 0. That is the same mistake as the `t_q` bug in section 3.4, still sitting in `mb_q` and `nb_q`. The tests never use M or N above 64, so nothing catches it yet. Put the cast around the whole expression, or make sure the cast width holds x+3 before the shift.

Drill questions

1. Work out `mb_q`, `nb_q`, `kn_q`, `mn_q` and `t_q` for M = 10, N = 7, K = 33.
2. Prove (x+3) >> 2 = ceil(x/4) for x = 0..8 by hand.
3. Why does the engine latch `k_q` (unpadded) and also `kn_q` (padded)? Which piece uses which?
4. What does `BLK_W'(cmd_m + 3) >> 2` give for M = 256? How wide does the cast need to be?
5. Why can't later logic use `cmd_k` directly?

### 2.2 Nested counters

Think of an odometer with four wheels, innermost first:

| Wheel | Signal | Range | Advances when |
|---|---|---|---|
| step | `step_cnt` | 0..15 | every `rd_fire` |
| chunk | `chunk_cnt` | 0..T | `step_cnt` wraps from 15 |
| tile col | `tj_blk` | 0..Nb-1 | in `S_NEXT` |
| tile row | `ti_blk` | 0..Mb-1 | in `S_NEXT`, when `tj_blk` wraps |

`step_cnt` and `chunk_cnt` reset on `cmd_go` and in `S_NEXT` (start of every tile). `ti_blk` and `tj_blk` reset on `cmd_go`.

**kk.** `kk = {chunk_cnt, step_cnt}`. Because `step_cnt` is exactly 4 bits (`STEP_W = $clog2(16)`), concatenating puts `chunk_cnt` in the bits worth 16, so `kk = 16*chunk_cnt + step_cnt` with no adder. This is the same idea as a cache address: tag bits on top, offset bits below. It only works because CHUNK_LEN is a power of 2.

**kvalid.** `kvalid = (kk < k_q)`. The counters always run a full 16 steps per chunk because the array always loads 16. When K is not a multiple of 16, the last chunk has steps with kk >= K. Those steps still count (`rd_fire` still advances), but no RAM read is issued and zeros are fed instead.

**Tile order.** `tj_blk` is the inner loop, `ti_blk` the outer loop. So for Mb = 2, Nb = 3 the tiles go (0,0) (0,1) (0,2) (1,0) (1,1) (1,2).

**last_tile.** `(ti_blk == mb_q - 1) && (tj_blk == nb_q - 1)`. The FSM reads it in `S_NEXT`, before the counters move.

Drill questions

1. For K = 20, list kk and kvalid for every `rd_fire` of one tile. How many real reads are there? How many zero steps?
2. Why is `kk` a concatenation and not `chunk_cnt * 16 + step_cnt`? Would the hardware differ?
3. What breaks if CHUNK_LEN were 12?
4. Write out the (ti, tj) order for M = 9, N = 5.
5. Why do `step_cnt` and `chunk_cnt` need to reset in `S_NEXT` and not only on `cmd_go`?

### 2.3 Address adders (no multipliers)

The addresses we want (spec section 4):

```
west addr  = l_base + ti_blk * Kn + kk
north addr = r_base + tj_blk * Kn + kk
result addr = c_base + tj_blk * Mn + 4 * ti_blk + out_row_idx
```

A multiply in the address path is slow and big. But the tile counters only ever step by 1, so `ti_blk * Kn` only ever grows by Kn. Keep a running sum instead:

| Running base | Holds | On tj step (same row) | On tj wrap (next row) |
|---|---|---|---|
| `w_base` | l_base + ti_blk * Kn | unchanged | `+ kn_q` |
| `n_base` | r_base + tj_blk * Kn | `+ kn_q` | back to `r_base_q` |
| `c_col_base` | c_base + tj_blk * Mn | `+ mn_q` | back to `c_base_q` |
| `c_row_off` | 4 * ti_blk | unchanged | `+ 4` |

Then the ports are just one add each:

```
opw_addr = w_base + kk;
opn_addr = n_base + kk;
rs_waddr = c_col_base + c_row_off + out_row_idx;
```

**Why the stride is Kn and not K.** Each stored matrix pads its dimensions up to a multiple of 4, so one 4-wide block of rows (or columns) takes Kn words. The words between K and Kn are padding and never read, because `kvalid` blocks reads for kk >= K.

**Why the result layout is column-block major.** Result word `c_base + tj*Mn + 4*ti + r` holds row 4*ti+r, columns 4*tj..4*tj+3 of C. Inside one column block the rows are consecutive. That is the same shape as the ROWW operand layout, so C is already laid out the way a later GEMM wants to read it as an R operand (after the vector unit turns FP32 back into BF16).

Drill questions

1. Prove by induction that `w_base` always equals `l_base_q + ti_blk * kn_q`.
2. Why does `n_base` go back to `r_base_q` on a wrap, while `w_base` keeps adding?
3. For l_base = 0x20, K = 10, M = 9: list the first and last west address of every tile row.
4. What would the result address be for C[6][9] with c_base = 0x100, M = 9?
5. If we added a multiplier instead, what would it cost and where would it hurt timing?

### 2.4 Read and feed timing (rd_fire, kvalid_q)

This is the part that trips people up, so draw it.

The operand RAM has **1-cycle read latency**. You put the address out in cycle t, and the data shows up in cycle t+1. The array samples `a_flat` / `b_flat` in the cycle `sa_in_ready` is high. So the engine must issue the read **one cycle early**, which is why the array gives us `sa_in_ready_next`.

```
cycle:          t                 t+1
engine:     rd_fire = 1        sa_in_ready = 1
            opw_en, opw_addr   opw_rdata valid
            (if kvalid)        kvalid_q = 1 -> sa_a_flat = opw_rdata
```

- `rd_fire = (state == S_FEED || state == S_START) && sa_in_ready_next`. One `rd_fire` = one k-step slot, real or padding.
- `opw_en = opn_en = rd_fire && kvalid` (the RTL spells it out, but that is what it is).
- `kvalid_q <= rd_fire && kvalid` is the "this cycle's rdata is real" flag, delayed to line up with the data.
- `sa_a_flat = (sa_in_ready && kvalid_q) ? opw_rdata : '0`. If the slot was padding, or the array is not sampling, drive zeros.

Notice the feed mux does **not** look at `state`. On the last read, the FSM has already moved to `S_DRAIN` when the data comes back. If the mux checked for `S_FEED`, the last k-step of every tile would be zeroed.

Between chunks the array sits in COMPUTE for 5 cycles with `in_ready_next` low. Nothing advances, and the engine just waits. The engine never counts the array's cycles itself; it only reacts to `in_ready_next`.

Drill questions

1. Draw a timing table for the first 4 cycles of a tile: state, sa_start, sa_in_ready_next, rd_fire, kk, opw_en, kvalid_q, sa_in_ready, sa_a_flat.
2. Why does `kvalid_q` exist? What would go wrong if the mux used `kvalid` instead?
3. Why must `rd_fire` include `S_START`? (Hint: section 3.4.)
4. Why is feeding zero for a padding step safe for the sum? Is it safe if the other operand is Inf?
5. The comment says `opn_en` is redundant. What would you need to share one read port?

### 2.5 The FSM

Six states, and each one has one job:

| State | Job | Leaves when | Goes to |
|---|---|---|---|
| `S_IDLE` | wait, latch, check | `cmd_valid && !cmd_bad` | `S_START` |
| `S_START` | pulse `sa_start` for one cycle | always, next cycle | `S_FEED` |
| `S_FEED` | let `rd_fire` run the counters | `rd_fire` on step 15 of chunk T (the last slot) | `S_DRAIN` |
| `S_DRAIN` | write the 4 drained rows | `rows_written == N && !sa_busy` | `S_NEXT` |
| `S_NEXT` | move tile counters and bases | always, next cycle | `S_DONE` if `last_tile`, else `S_START` |
| `S_DONE` | pulse `done` | always, next cycle | `S_IDLE` |

Things to notice:

- `S_START` exists only so `sa_start = (state == S_START)` is a clean one-cycle pulse.
- `S_FEED` exits on the last **slot**, not the last real read. With K = 20 that is the 32nd `rd_fire`, even though only 20 of them read RAM.
- `S_DRAIN` waits for the array to go idle, so the next `sa_start` never hits a busy array.
- `S_NEXT` is a spare cycle where the counters move. Because `last_tile` is read in `S_NEXT` before the counters change, it still points at the tile that just finished.

**A thing worth a look: `rows_written`.** It counts up on every cycle except `S_START`, not on `sa_out_valid`, and it uses blocking `=` inside `always_ff`. It is 3 bits wide, so it wraps every 8 cycles, and `S_DRAIN` waits until it happens to read 4 again after the array goes idle. Tests pass because the delay is the same every time and the perf check measures it, but it can cost up to 7 extra cycles per tile. Counting `sa_out_valid` and using `<=` would make the exit mean what the name says. (`done_lockout` in the perf block has the same blocking `=` and is never set to 1, so it does nothing today.)

Drill questions

1. Draw the state diagram from memory, with every exit condition.
2. Why does the FEED exit check `rd_fire` and not just `step_cnt == 15 && chunk_cnt == t_q`?
3. What would happen if `S_DRAIN` only checked `rows_written == N`?
4. Count the cycles for one tile with K = 16 and with K = 40. Compare with `(T+1)*(16+2N) + N + c0`.
5. Why is `last_tile` safe to read in `S_NEXT`?
6. Fix `rows_written` on paper: what should it count, and what should reset it?

### 2.6 Drain writer, status, perf

**Drain writer.** Combinational pass-through:

```
rs_we = sa_out_valid;
rs_waddr = c_col_base + c_row_off + RS_ADDR_W'(sa_out_row_idx);
rs_wdata = sa_out_row;
```

Rows come out bottom first, but `out_row_idx` carries the real row number, so the address is right whatever the order. Registering these would cost one cycle and give `rs_*` clean timing; that is the open "Decide" in the comment.

**Status.**

- `cmd_ready = (state == S_IDLE)`
- `busy = (state != S_IDLE)`
- `done = (state == S_DONE)`, a one-cycle pulse after the last write
- `err`, a registered one-cycle pulse when a bad command is offered in IDLE

**Perf counters.** Both reset on `cmd_go`, so they describe the last command only.

- `perf_cycles` counts every cycle `busy` is high.
- `perf_tiles` counts `S_NEXT` cycles, one per tile.

The test checks `perf_cycles = tiles * ((T+1)*(16+2N) + N + c0) + c1`, where c0 is the engine's per-tile overhead (START, NEXT, DRAIN wait) and c1 its per-command overhead (IDLE accept, DONE). The bench measures c0 and c1 on the first multi-tile command, then holds them.

Drill questions

1. Why is `done` combinational from state but `err` is registered?
2. What are c0 and c1 in our design? Find them in a test log, then explain each cycle.
3. What would change if `rs_*` were registered?
4. Why must the perf counters reset on `cmd_go` and not only on `rst_n`?

---

## 3. Test flow

### 3.1 Files

`python tb/gen_gemm_vectors.py` writes everything to `tb/vectors/gemm/`. Expected results come from `trn1_golden.gemm(..., mode="bitexact")`; the generator does no math of its own.

Every `.hex` file is a RAM dump for `$readmemh`: **line number = address**.

| File | Word | Contents |
|---|---|---|
| `<part>_op.hex` | 64 bits | operand image, 4 BF16 per word, element 0 in bits [15:0] |
| `<part>_rs_exp.hex` | 128 bits | expected result image, 4 FP32 per word, column 0 in bits [31:0]. Unwritten words hold the sentinel |
| `rs_init.hex` | 128 bits | the sentinel (0xDEADBEEF) the result buffer is preloaded with, so a stray write shows up |
| `<part>_cmds.hex` | 128 bits | one command per line, ends with an all-ones word |
| `<part>_addr.hex` | 32 bits | every operand read in issue order, `{opw_addr[15:0], opn_addr[15:0]}`. Reads with kk >= K are not listed |
| `<part>.txt` | text | readable manifest: names, sizes, T, tiles, cycle formula |

**cmds format:** 8 x 16-bit fields, MSB first: `l_base r_base c_base m n k flags addr_off`. `flags[0]` = expect err. `addr_off` is where this command's reads start in `_addr.hex`.

Example, first line of `t1_cmds.hex`:

```
0000 0010 0000 0008 0008 0008 0000 0000
l=0  r=0x10 c=0 M=8 N=8  K=8  ok   addr line 0
```

and the first line of `t1_addr.hex` is `0000 0010`: west reads address 0, north reads 0x10.

### 3.2 Suites

| Suite | What it covers |
|---|---|
| t1 | address streams, the 3 GEMM modes at 8x8x8 |
| t2 | one tile, K = 1, 4, 15, 16 |
| t3 | multi-chunk, K = 17, 32, 64, 256 |
| t4 | ragged shapes, each dim 1..40, all 4 transpose combinations (split into parts p0..p13) |
| t5 | the 5 GEMMs of one training step, Config A and Config B |
| t6 | values: signed zeros, cancellation across chunks, Inf, NaN, wide exponents |
| t7 | protocol: short commands back to back, bad commands in between |
| t8 / t9 | all parts; t9 also makes perf count toward PASS/FAIL |

Run: `scripts/run_tests.sh gemm` (all) or `scripts/run_tests.sh gemm t3` (one suite).

### 3.3 Check tags

Each part prints one line: `PASS t3 (4 cmds): addr 0, bounds 0, data 0 words, proto 0, perf 0`. Failures print with these tags:

- **[addr]** an operand read did not match the next line of `_addr.hex`. Points at the counters or the address adders.
- **[bounds]** a read fell outside L's or R's block, or a write outside C's region. Points at strides or tile counter wrap.
- **[data]** a result word differs from `_rs_exp.hex` (the whole buffer is compared, sentinels too). If addr is clean, look at feed timing (`kvalid_q`, zeroing).
- **[proto]** `err`/`done`/`busy` pulses, `sa_num_tiles`, nonzero feed while `!sa_in_ready`, X on control.
- **[perf]** `perf_cycles` or `perf_tiles` off. Reported always, only counted with `+PERF` or t9.

Read them in that order: an addr error usually causes data errors downstream, so fix the first one first.

### 3.4 Bugs found so far (lessons)

1. **`t_q` cast truncation.** Casting `cmd_k - 1` down to `CHUNK_W` bits before the `>> 4` throws away the bits the shift needs. Lesson: cast the result, not the input, and check the cast width can hold the intermediate value. The same pattern is still in `mb_q` / `nb_q` (section 2.1).
2. **`in_ready_next` timing.** The controller's "next" signal was really the same-cycle `in_ready` (`LOAD && cnt < K`). With a 1-cycle RAM, the read has to go out the cycle *before* the array samples. Lesson: for every handshake, write down which cycle each side acts in, and check "next" really means next.
3. **`S_START` missing from `rd_fire`.** The array is ready for its first input right after `sa_start`, so the first read must go out in `S_START`. Without it, `opw_en` fired in START but the counters did not move, so kk = 0 was read twice and everything after was off by one. Lesson: the read enable and the counter advance must come from the same signal.
4. **Perf counters not reset per command.** They only reset on `rst_n`, so back-to-back commands added up. Lesson: per-command state resets on accept (`cmd_go`), not just on reset. t7 runs commands back to back with no reset, which is what caught it.

Drill questions

1. Decode the second line of `t1_cmds.hex` by hand.
2. You see `[addr]` errors starting at the second tile of every command, and the first tile is clean. Which piece do you look at first?
3. `[data]` fails only for K = 17 and K = 33, addr is clean. What is your first guess?
4. Why does the bench preload the result buffer with a sentinel?
5. Why did the perf bug only show up in a multi-command part?

---

## 4. How to drill the engine

1. Close the RTL. Rewrite each piece from this guide in a blank file, one `always` block at a time.
2. Diff against `rtl/gemm_engine.sv`.
3. Run `scripts/run_tests.sh gemm t2`, then t3, then everything.
4. Break one thing on purpose (drop `S_START` from `rd_fire`, use `kvalid` instead of `kvalid_q`, skip the `n_base` wrap) and predict which tag fails before you run it.
