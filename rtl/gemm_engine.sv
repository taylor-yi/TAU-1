// GEMM engine (M3): runs one command C = op(L) x op(R) on systolic_array_top.
//
// SKELETON ONLY. Ports, state enum and register declarations are done;
// every always block is a TODO for you to fill in. Source of truth is the
// "M3 GEMM Engine Spec" doc (sections referenced as "spec §n").
//
// Operand layout (spec §4), one 64-bit word = N = 4 BF16 values:
// west word at addr = L[i..i+3][kk] (rows i..i+3 of L at one k)
// north word at addr = R[kk][j..j+3] (one k, cols j..j+3 of R)
// Consecutive addresses step kk. Block stride is Kn = ceil(K/4)*4.
// west addr = cmd_l_base + ti_blk * Kn + kk
// north addr = cmd_r_base + tj_blk * Kn + kk
// A transpose is just a second copy of the matrix at another base address,
// so the engine never knows which mode it is in.
// Result layout: one 128-bit word = one drained tile row (N x FP32)
// rs addr = cmd_c_base + tj_blk * Mn + 4 * ti_blk + out_row_idx
//
// Tile order (spec §6): tj_blk is the inner loop, ti_blk the outer loop.
// Build order: compile with sa_pkg.sv and gemm_pkg.sv listed first.
`timescale 1ns/1ps
module gemm_engine
import sa_pkg::*;
import gemm_pkg::*; (
    input logic clk,
    input logic rst_n,

    // Command
    input logic cmd_valid,
    output logic cmd_ready, // high only in IDLE
    input logic [ADDR_W - 1:0] cmd_l_base, // operand addr of L block 0 (copy chosen by host)
    input logic [ADDR_W - 1:0] cmd_r_base, // operand addr of R block 0
    input logic [RS_ADDR_W - 1:0] cmd_c_base, // result addr of C block 0
    input logic [DIM_W - 1:0] cmd_m, // output rows, unpadded
    input logic [DIM_W - 1:0] cmd_n, // output cols, unpadded
    input logic [DIM_W - 1:0] cmd_k, // reduction length, unpadded (1..MAX_K)

    // Status
    output logic busy, // accept .. last result write
    output logic done, // 1-cycle pulse after last write
    output logic err, // 1-cycle pulse on a bad command

    // Operand buffer, west read port (1-cycle latency)
    output logic opw_en,
    output logic [ADDR_W - 1:0] opw_addr,
    input logic [WORD_W - 1:0] opw_rdata, // valid the cycle after opw_en

    // Operand buffer, north read port (1-cycle latency)
    output logic opn_en,
    output logic [ADDR_W - 1:0] opn_addr,
    input logic [WORD_W - 1:0] opn_rdata,

    // Result buffer write
    output logic rs_we,
    output logic [RS_ADDR_W - 1:0] rs_waddr,
    output logic [RS_WORD_W - 1:0] rs_wdata, // one tile row: N x FP32

    // Systolic array
    output logic sa_start,
    output logic [CHUNK_W - 1:0] sa_num_tiles, // chunks - 1 = ceil(K/16) - 1
    output logic [N*16 - 1:0] sa_a_flat, // west column for this LOAD cycle
    output logic [N*16 - 1:0] sa_b_flat, // north row for this LOAD cycle
    input logic sa_in_ready, // array samples a/b_flat this cycle
    input logic sa_in_ready_next, // in_ready will be high next cycle
    input logic [N*32 - 1:0] sa_out_row,
    input logic sa_out_valid,
    input logic [$clog2(N)-1:0] sa_out_row_idx, // bottom row first
    input logic sa_busy,

    // Perf
    output logic [31:0] perf_cycles, // cycles while busy, last command
    output logic [15:0] perf_tiles // tiles finished, last command
);

    // Local widths
    localparam int BLK_W = DIM_W - $clog2(N) + 1; // tile-block counters (up to ceil(MAX/4))
    localparam int KK_W = $clog2(MAX_K) + 1; // kk = 16*chunk + step, up to 16*(T+1)
    localparam int ROW_W = $clog2(N) + 1; // rows written for this tile, 0..N

    // FSM
    typedef enum logic [2:0] {
        S_IDLE, // wait for command, latch it, check it
        S_START, // pulse sa_start for the current tile
        S_FEED, // issue reads on in_ready_next, drive data on in_ready, all chunks
        S_DRAIN, // array in COMPUTE/DRAIN: catch the N drained rows, write them
        S_NEXT, // advance tile counters and base registers
        S_DONE // pulse done, drop busy
    } state_t;

    state_t state, next_state;

    assign cmd_ready = (state == S_IDLE);
    assign sa_start = (state == S_START);
    logic rd_fire;
    assign rd_fire = (state == S_FEED) && sa_in_ready_next; //still reading essentially

    // Latched command and derived sizes (set in IDLE on accept)
    logic [ADDR_W - 1:0] l_base_q, r_base_q;
    logic [RS_ADDR_W - 1:0] c_base_q;
    logic [DIM_W - 1:0] k_q; // unpadded K, for kvalid (kk < K)
    logic [BLK_W - 1:0] mb_q; // Mb = ceil(M/4): tile rows
    logic [BLK_W - 1:0] nb_q; // Nb = ceil(N/4): tile cols
    logic [DIM_W:0] kn_q; // Kn = ceil(K/4)*4: operand block stride
    logic [DIM_W:0] mn_q; // Mn = Mb*4: result column-block stride
    logic [CHUNK_W - 1:0] t_q; // T = ceil(K/16) - 1 -> sa_num_tiles

    logic cmd_bad; // K == 0, K > MAX_K, M == 0 or N == 0

    // Tile, chunk and k counters
    logic [BLK_W - 1:0] ti_blk; // tile row index (outer loop)
    logic [BLK_W - 1:0] tj_blk; // tile col index (inner loop)
    logic [CHUNK_W - 1:0] chunk_cnt; // p: which 16-long chunk is being read
    logic [STEP_W - 1:0] step_cnt; // k: step within the chunk (0..15)
    logic [KK_W - 1:0] kk; // 16*p + k (can be a counter or a wire)
    logic kvalid; // kk < K for the read issued this cycle
    logic kvalid_q; // kvalid delayed 1 cycle, lines up with *_rdata
    logic [ROW_W - 1:0] rows_written; // drained rows written for this tile
    logic last_tile; // ti_blk == Mb-1 && tj_blk == Nb-1

    // Running address pointers (no multipliers in the address path)
    logic [ADDR_W - 1:0] w_base; // l_base + ti_blk*Kn, steps by Kn when ti_blk advances
    logic [ADDR_W - 1:0] n_base; // r_base + tj_blk*Kn, steps by Kn when tj_blk advances
    logic [RS_ADDR_W - 1:0] c_col_base; // c_base + tj_blk*Mn, steps by Mn when tj_blk advances
    logic [RS_ADDR_W - 1:0] c_row_off; // 4*ti_blk, steps by 4 when ti_blk advances

    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state <= IDLE;
        end else begin
            state <= next_state;
        end
    end

    // 2. Next-state logic
    always_comb begin
        next_state = state;
        case(state)
            S_IDLE: begin
                if (cmd_valid && !cmd_bad) begin
                    next_state = S_START;
                end
            end
            S_START: begin //exists purely to pulse start signal high, essentially start tile
                next_state = S_FEED;
            end
            S_FEED: begin // Feed until we are about to be done feeding the current chunk
                if(rd_fire && (step_cnt == CHUNK_LEN - 1) && (chunk_cnt == t_q)) begin
                    next_state = S_DRAIN;
                end
            end
            S_DRAIN: begin
                if((rows_written == N) && !sa_busy) begin
                    next_state <= S_NEXT;
                end
            end
            S_NEXT: begin
                next_state = last_tile ? S_DONE : S_START;
            end
            S_DONE: begin
                next_state = S_IDLE;
            end
            default: begin
                next_state = S_IDLE; 
            end
        endcase
        // Question for you: do you need FEED and DRAIN as separate states, or is one
        // RUN state (like the spec) with the reads/writes gated by in_ready/out_valid simpler?
    end

    // 3. Command check (combinational)
    always_comb begin
        cmd_bad = 1'b0;
        cmd_bad = (cmd_k > MAX_K) || ~(|cmd_k) || ~(|cmd_m) || ~(|cmd_n);
    end

    // 4. Latch command and derived sizes
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            l_base_q <= '0;
            r_base_q <= '0;
            c_base_q <= '0;
            k_q <= '0;
            mb_q <= '0;
            nb_q <= '0;
            kn_q <= '0;
            mn_q <= '0;
            t_q <= '0;
        end else begin
            if(cmd_valid && cmd_ready && !cmd_bad) begin
                l_base_q <= cmd_l_base;
                r_base_q <= cmd_r_base;
                c_base_q <= cmd_c_base;
                k_q <= cmd_k;
                mb_q <= (cmd_m + 3) >> 2;
                nb_q <= (cmd_n + 3) >> 2;
                kn_q <= (cmd_k + 3) & ~3;
                mn_q <= (cmd_m + 3) & ~3;
                t_q <= (cmd_k-1) >> 4;
            end
        end
        // TODO: on cmd_valid && cmd_ready && !cmd_bad, latch l/r/c base and k, and compute
        // mb_q = ceil(M/4) -> (cmd_m + 3) >> 2
        // nb_q = ceil(N/4) -> (cmd_n + 3) >> 2
        // kn_q = ceil(K/4) * 4 -> (cmd_k + 3) & ~3
        // mn_q = mb_q * 4 -> just a shift
        // t_q = ceil(K/16) - 1 -> (cmd_k - 1) >> 4
        // Only shifts and adds: no real divider needed because N and 16 are powers of 2.
    end

    // =====================================================================
    // 5. Tile counters and running bases (advance in S_NEXT, clear on accept)
    // =====================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        // TODO: on accept: ti_blk = tj_blk = 0, w_base = l_base, n_base = r_base,
        // c_col_base = c_base, c_row_off = 0.
        // TODO: in S_NEXT:
        // tj_blk + 1, n_base + Kn, c_col_base + Mn
        // if tj_blk wraps at Nb: tj_blk = 0, n_base = r_base_q, c_col_base = c_base_q,
        // ti_blk + 1, w_base + Kn, c_row_off + 4
    end

    // TODO: last_tile = (ti_blk == mb_q - 1) && (tj_blk == nb_q - 1).

    // =====================================================================
    // 6. Chunk / step (kk) counters and kvalid
    // =====================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        // TODO: clear chunk_cnt / step_cnt in S_START (or on entry to it).
        // Each cycle a read is issued (sa_in_ready_next high in START/FEED):
        // step_cnt + 1; when step_cnt hits 15, step_cnt = 0 and chunk_cnt + 1.
        // kvalid_q <= kvalid (the data for that read comes back next cycle).
        // Note: in_ready_next is already 1 in the START cycle, so kk = 0 is read there.
    end

    // TODO: kk = {chunk_cnt, step_cnt} (16*p + k, free because 16 is a power of 2)
    // TODO: kvalid = (kk < k_q) -> past K, skip the read and feed zero later.

    // =====================================================================
    // 7. Operand reads (combinational: address = running base + kk)
    // =====================================================================
    always_comb begin
        // TODO: opw_en = sa_in_ready_next && kvalid && (state is START or FEED)
        // opw_addr = w_base + kk
        // opn_en = same enable
        // opn_addr = n_base + kk
    end

    // =====================================================================
    // 8. Array feed (combinational)
    // =====================================================================
    always_comb begin
        // TODO: sa_start = (state == S_START)
        // sa_num_tiles = t_q
        // sa_a_flat = (sa_in_ready && kvalid_q) ? opw_rdata : '0
        // sa_b_flat = (sa_in_ready && kvalid_q) ? opn_rdata : '0
        // Zeros whenever not feeding: the skew registers shift every LOAD/COMPUTE cycle,
        // so a stale word here is added into the next chunk.
    end

    // =====================================================================
    // 9. Drain writer: one result word per sa_out_valid
    // =====================================================================
    always_comb begin
        // TODO: rs_we = sa_out_valid
        // rs_waddr = c_col_base + c_row_off + sa_out_row_idx
        // rs_wdata = sa_out_row
        // Rows arrive bottom first (idx 3,2,1,0): use the index, don't assume order.
        // Decide: drive these combinationally from sa_out_* or register them (1 cycle later).
    end

    always_ff @(posedge clk or negedge rst_n) begin
        // TODO: rows_written: clear in S_START, +1 on every sa_out_valid.
    end

    // =====================================================================
    // 10. Status outputs
    // =====================================================================
    always_comb begin
        // TODO: cmd_ready = (state == S_IDLE)
        // busy = (state != S_IDLE)
        // done = (state == S_DONE)
    end

    always_ff @(posedge clk or negedge rst_n) begin
        // TODO: err: 1-cycle pulse when cmd_valid && cmd_ready && cmd_bad, else 0.
    end

    // =====================================================================
    // 11. Perf counters
    // =====================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        // TODO: on accept clear both. perf_cycles + 1 every cycle busy is high.
        // perf_tiles + 1 in S_NEXT. Hold values after DONE for the testbench.
    end

endmodule
