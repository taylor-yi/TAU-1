// Testbench for rtl/gemm_engine.sv (M3 GEMM Engine Spec, section 7).
//
// DUT: gemm_engine + the real systolic_array_top. Operand buffer is two
// tb_only_gemm_block_ram copies (one per read port, same image), result
// buffer is a behavioral array in this file.
//
// Vectors come from tb/gen_gemm_vectors.py (tb/vectors/gemm/). Each part is
// one operand image + one command list, run back to back with no reset in
// between; the bench resets between parts. Every part checks:
//   addr   every {opw_addr, opn_addr} read against <part>_addr.hex, in order (T1)
//   bounds reads inside [base, base + Mb or Nb x Kn), writes inside C's region (T8)
//   data   whole result buffer against <part>_rs_exp.hex, sentinel words included
//   proto  err/done/busy pulses, sa_num_tiles, zeros while !sa_in_ready, X on control
//   perf   perf_cycles = tiles x ((T+1)(16+2N) + N + c0) + c1, = busy cycles seen here,
//          perf_tiles = tiles (T9)
// perf only counts toward PASS/FAIL with +PERF or +SUITE=t9; otherwise it is reported.
//
// Plusargs:
//   +SUITE=t1|t2|...|t7|t8|t9|all  which parts to run (t4 = t4_p0..t4_p13; t8, t9 = all)
//   +PART=t4_p3                    one part only
//   +VECDIR=vectors/gemm           vector folder
//   +PERF                          count perf mismatches as failures
//   +C0=n +C1=n                    perf_cycles = tiles x ((T+1)(16+2N) + N + C0) + C1.
//                                  Default: both measured on the first command with 2+ tiles,
//                                  then held (earlier 1-tile commands are not perf-checked).
//   +INREADY=spec                  in_ready / in_ready_next per spec section 8, from controller state
//   +MAXERR=n                      messages printed per category per part (default 5)
//
// in_ready: systolic_array_top only has in_ready_next. By default the bench
// wires it to sa_in_ready_next and builds sa_in_ready as it delayed one cycle
// (that is what "next" means). +INREADY=spec derives both from the
// controller's state as spec section 8 defines them (see below).
`timescale 1ns/1ps
module tb_gemm_engine import sa_pkg::*; import gemm_pkg::*; ;
    localparam int MAX_CMDS = 64;
    localparam int MAX_ADDRS = 16384;
    localparam int MAX_PARTS = 64;
    localparam int TIMEOUT = 20000; // cycles without progress before a command is called hung

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #5 clk = ~clk;

    // ---------------------------------------------------------------- DUT wiring
    logic cmd_valid = 1'b0;
    logic cmd_ready;
    logic [ADDR_W - 1:0] cmd_l_base = '0;
    logic [ADDR_W - 1:0] cmd_r_base = '0;
    logic [RS_ADDR_W - 1:0] cmd_c_base = '0;
    logic [DIM_W - 1:0] cmd_m = '0;
    logic [DIM_W - 1:0] cmd_n = '0;
    logic [DIM_W - 1:0] cmd_k = '0;
    logic busy, done, err;
    logic opw_en, opn_en;
    logic [ADDR_W - 1:0] opw_addr, opn_addr;
    logic [WORD_W - 1:0] opw_rdata, opn_rdata;
    logic rs_we;
    logic [RS_ADDR_W - 1:0] rs_waddr;
    logic [RS_WORD_W - 1:0] rs_wdata;
    logic sa_start;
    logic [CHUNK_W - 1:0] sa_num_tiles;
    logic [N*16 - 1:0] sa_a_flat, sa_b_flat;
    logic sa_in_ready, sa_in_ready_next;
    logic [N*32 - 1:0] sa_out_row;
    logic sa_out_valid;
    logic [$clog2(N) - 1:0] sa_out_row_idx;
    logic sa_busy, sa_done;
    logic [31:0] perf_cycles;
    logic [15:0] perf_tiles;

    bit in_ready_spec = 1'b0;
    logic sa_irn_port, sa_ir_delayed, sa_irn_spec;
    logic [31:0] ctrl_next_cnt;

    gemm_engine dut (
        .clk(clk), .rst_n(rst_n),
        .cmd_valid(cmd_valid), .cmd_ready(cmd_ready),
        .cmd_l_base(cmd_l_base), .cmd_r_base(cmd_r_base), .cmd_c_base(cmd_c_base),
        .cmd_m(cmd_m), .cmd_n(cmd_n), .cmd_k(cmd_k),
        .busy(busy), .done(done), .err(err),
        .opw_en(opw_en), .opw_addr(opw_addr), .opw_rdata(opw_rdata),
        .opn_en(opn_en), .opn_addr(opn_addr), .opn_rdata(opn_rdata),
        .rs_we(rs_we), .rs_waddr(rs_waddr), .rs_wdata(rs_wdata),
        .sa_start(sa_start), .sa_num_tiles(sa_num_tiles),
        .sa_a_flat(sa_a_flat), .sa_b_flat(sa_b_flat),
        .sa_in_ready(sa_in_ready), .sa_in_ready_next(sa_in_ready_next),
        .sa_out_row(sa_out_row), .sa_out_valid(sa_out_valid), .sa_out_row_idx(sa_out_row_idx),
        .sa_busy(sa_busy),
        .perf_cycles(perf_cycles), .perf_tiles(perf_tiles)
    );

    systolic_array_top u_sa (
        .clk(clk), .rst_n(rst_n), .start(sa_start), .num_tiles(sa_num_tiles),
        .a_flat(sa_a_flat), .b_flat(sa_b_flat),
        .out_row(sa_out_row), .out_valid(sa_out_valid), .out_row_idx(sa_out_row_idx),
        .busy(sa_busy), .in_ready_next(sa_irn_port), .done(sa_done)
    );

    // +INREADY=spec instead builds both from the controller's state, the way
    // spec section 8 defines them, so the engine can be tested on its own:
    //   in_ready = LOAD && cycle_cnt < K (what the controller calls in_ready_next today)
    //   in_ready_next = next_state == LOAD && next cycle_cnt < K

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) sa_ir_delayed <= 1'b0;
        else sa_ir_delayed <= sa_irn_port;
    end

    always_comb begin
        ctrl_next_cnt = (u_sa.u_ctrl.state != u_sa.u_ctrl.next_state) ? 0 : 32'(u_sa.u_ctrl.cycle_cnt) + 1;
        sa_irn_spec = (u_sa.u_ctrl.next_state == u_sa.u_ctrl.LOAD) && (ctrl_next_cnt < K);
        sa_in_ready_next = in_ready_spec ? sa_irn_spec : sa_irn_port;
        sa_in_ready = in_ready_spec ? sa_irn_port : sa_ir_delayed;
    end

    // Operand buffer: one copy per read port, same image in both.
    tb_only_gemm_block_ram u_opw (
        .clk(clk), .rst_n(rst_n), .wr_en(1'b0), .rd_en(opw_en),
        .addr(opw_addr), .wr_data('0), .rd_data(opw_rdata)
    );
    tb_only_gemm_block_ram u_opn (
        .clk(clk), .rst_n(rst_n), .wr_en(1'b0), .rd_en(opn_en),
        .addr(opn_addr), .wr_data('0), .rd_data(opn_rdata)
    );

    // Result buffer.
    logic [RS_WORD_W - 1:0] rs_mem [RS_DEPTH];
    logic [RS_WORD_W - 1:0] rs_exp [RS_DEPTH];
    always @(posedge clk) begin
        if (rs_we === 1'b1) rs_mem[rs_waddr] <= rs_wdata;
    end

    // ---------------------------------------------------------------- vectors
    string vecdir, suite, only_part;
    string part_names [MAX_PARTS];
    int n_parts;

    logic [127:0] cmd_words [MAX_CMDS];
    logic [31:0] addr_words [MAX_ADDRS];
    int n_cmds, n_addrs;

    // Decoded command fields
    string c_name [MAX_CMDS];
    int c_lb [MAX_CMDS], c_rb [MAX_CMDS], c_cb [MAX_CMDS];
    int c_m [MAX_CMDS], c_n [MAX_CMDS], c_k [MAX_CMDS];
    int c_bad [MAX_CMDS], c_off [MAX_CMDS];
    int c_mb [MAX_CMDS], c_nb [MAX_CMDS], c_kn [MAX_CMDS], c_mn [MAX_CMDS];
    int c_t [MAX_CMDS], c_tiles [MAX_CMDS], c_per [MAX_CMDS];

    function automatic bit file_ok(string path);
        int fd;
        fd = $fopen(path, "r");
        if (fd == 0) return 1'b0;
        $fclose(fd);
        return 1'b1;
    endfunction

    task automatic load_index();
        int fd, r;
        string s;
        n_parts = 0;
        fd = $fopen({vecdir, "/index.txt"}, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %s/index.txt (run python tb/gen_gemm_vectors.py)", vecdir);
            $finish;
        end
        while (!$feof(fd) && n_parts < MAX_PARTS) begin
            r = $fscanf(fd, "%s", s);
            if (r == 1 && s.len() > 0) begin
                part_names[n_parts] = s;
                n_parts++;
            end
        end
        $fclose(fd);
    endtask

    // Read "%h" words until EOF or an all-ones word (cmds) into the given array.
    task automatic load_cmds(string path);
        int fd, r;
        logic [127:0] w;
        n_cmds = 0;
        fd = $fopen(path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %s", path);
            $finish;
        end
        r = 1;
        while (r == 1 && n_cmds < MAX_CMDS) begin
            r = $fscanf(fd, "%h", w);
            if (r == 1 && &w) r = 0; // end-of-list word
            if (r == 1) begin
                cmd_words[n_cmds] = w;
                n_cmds++;
            end
        end
        $fclose(fd);
    endtask

    function automatic void load_addrs(string path);
        int fd, r;
        logic [31:0] w;
        n_addrs = 0;
        fd = $fopen(path, "r");
        if (fd == 0) return; // a part with only bad commands has none
        r = 1;
        while (r == 1 && n_addrs < MAX_ADDRS) begin
            r = $fscanf(fd, "%h", w);
            if (r == 1) begin
                addr_words[n_addrs] = w;
                n_addrs++;
            end
        end
        $fclose(fd);
    endfunction

    // Command names from <part>.txt: "idx name | ..." lines.
    function automatic void load_names(string path);
        int fd, n, idx, bar, sp;
        reg [8*256 - 1:0] lbuf;
        string line;
        for (int i = 0; i < MAX_CMDS; i++) c_name[i] = "?";
        fd = $fopen(path, "r");
        if (fd == 0) return;
        idx = 0;
        n = 1;
        while (n != 0) begin
            lbuf = '0;
            n = $fgets(lbuf, fd);
            line = $sformatf("%0s", lbuf);
            if (n != 0 && line.len() > 0 && line.substr(0, 0) != "#") begin
                sp = -1;
                bar = -1;
                for (int i = 0; i < line.len(); i++) begin
                    if (sp < 0 && line.substr(i, i) == " ") sp = i;
                    if (bar < 0 && line.substr(i, i) == "|") bar = i;
                end
                if (idx < MAX_CMDS && sp >= 0 && bar > sp + 1) c_name[idx] = line.substr(sp + 1, bar - 2);
                idx++;
            end
        end
        $fclose(fd);
    endfunction

    function automatic int ceil4(int x);
        return ((x + N - 1) / N) * N;
    endfunction

    task automatic decode_cmds();
        logic [127:0] w;
        for (int i = 0; i < n_cmds; i++) begin
            w = cmd_words[i];
            c_lb[i] = int'(w[127:112]);
            c_rb[i] = int'(w[111:96]);
            c_cb[i] = int'(w[95:80]);
            c_m[i] = int'(w[79:64]);
            c_n[i] = int'(w[63:48]);
            c_k[i] = int'(w[47:32]);
            c_bad[i] = int'(w[16]);
            c_off[i] = int'(w[15:0]);
            c_mb[i] = ceil4(c_m[i]) / N;
            c_nb[i] = ceil4(c_n[i]) / N;
            c_kn[i] = ceil4(c_k[i]);
            c_mn[i] = c_mb[i] * N;
            c_t[i] = (c_k[i] > 0) ? (c_k[i] - 1) / K : 0;
            c_tiles[i] = c_bad[i] ? 0 : c_mb[i] * c_nb[i];
            c_per[i] = (c_t[i] + 1) * (K + 2 * N) + N;
        end
    endtask

    // ---------------------------------------------------------------- run state (shared by driver and monitor)
    bit running = 1'b0; // monitor active
    bit perf_gate = 1'b0; // perf counts toward PASS/FAIL
    int maxerr = 5;
    int c0 = -1; // per-tile engine overhead, -1 = measure on the first command with 2+ tiles
    int c1 = 0; // per-command overhead (e.g. a DONE cycle); spec section 5 wants 0
    longint cycle = 0;

    int drv_idx; // command currently on the cmd_* pins
    int cur = -1; // last accepted command
    int acc_cnt, fin_cnt; // commands accepted / finished (done or err seen)
    int addr_ptr, reads_cmd, rows_cmd, starts_cmd, busy_cyc, err_cnt_cmd, done_cnt_cmd;
    bit perf_pending;
    bit done_prev;
    longint last_progress;

    int e_addr, e_bound, e_data, e_proto, e_perf;
    bit bad_write_shown;

    always @(posedge clk) cycle <= cycle + 1;

    // Element position of result-buffer word a inside command i: row, first column.
    function automatic string rs_pos(int i, int a);
        int off, tj, r;
        off = a - c_cb[i];
        tj = off / c_mn[i];
        r = off % c_mn[i];
        return $sformatf("C[%0d][%0d..%0d]", r, N * tj, N * tj + N - 1);
    endfunction

    // Which command owns result word a, -1 if none.
    function automatic int rs_owner(int a);
        for (int i = 0; i < n_cmds; i++) begin
            if (a >= c_cb[i] && a < c_cb[i] + (c_bad[i] ? N : c_tiles[i] * N)) return i;
        end
        return -1;
    endfunction

    function automatic string fp32_row(logic [RS_WORD_W - 1:0] w);
        string s;
        s = "";
        for (int j = 0; j < N; j++) s = {s, $sformatf("%h ", w[32*j +: 32])};
        return s;
    endfunction

    // Checks run when a command finishes, or when the next one is accepted.
    function automatic void finish_cmd(int i);
        int exp_reads;
        if (i < 0) return;
        if (c_bad[i]) begin
            if (err_cnt_cmd != 1) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cmd %0d (%s): expected 1 err pulse, saw %0d", i, c_name[i], err_cnt_cmd);
            end
            if (done_cnt_cmd != 0 || rows_cmd != 0 || reads_cmd != 0 || starts_cmd != 0) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cmd %0d (%s): bad command ran anyway (done %0d, writes %0d, reads %0d, sa_start %0d)",
                    i, c_name[i], done_cnt_cmd, rows_cmd, reads_cmd, starts_cmd);
            end
        end else begin
            exp_reads = c_tiles[i] * c_k[i];
            if (done_cnt_cmd != 1) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cmd %0d (%s): expected 1 done pulse, saw %0d", i, c_name[i], done_cnt_cmd);
            end
            if (err_cnt_cmd != 0) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cmd %0d (%s): err pulsed on a good command", i, c_name[i]);
            end
            if (reads_cmd != exp_reads) begin
                e_addr++;
                if (e_addr <= maxerr) $display("  [addr] cmd %0d (%s): %0d reads, expected %0d (tiles %0d x K %0d)", i, c_name[i], reads_cmd, exp_reads, c_tiles[i], c_k[i]);
            end
            if (rows_cmd != c_tiles[i] * N) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cmd %0d (%s): %0d result writes, expected %0d", i, c_name[i], rows_cmd, c_tiles[i] * N);
            end
            if (starts_cmd != c_tiles[i]) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cmd %0d (%s): %0d sa_start pulses, expected %0d (one per tile)", i, c_name[i], starts_cmd, c_tiles[i]);
            end
        end
    endfunction

    function automatic void check_perf(int i);
        int exp_cyc;
        if (c_bad[i]) return;
        if (c0 < 0 && c_tiles[i] < 2) return; // c0 and c1 can't be split on a 1-tile command
        if (c0 < 0) begin
            c0 = int'(perf_cycles) / c_tiles[i] - c_per[i];
            c1 = int'(perf_cycles) - c_tiles[i] * (c_per[i] + c0);
            $display("  [perf] measured on cmd %0d (%s): perf_cycles %0d = tiles %0d x (%0d + c0) + c1 -> c0 = %0d, c1 = %0d",
                i, c_name[i], perf_cycles, c_tiles[i], c_per[i], c0, c1);
        end
        exp_cyc = c_tiles[i] * (c_per[i] + c0) + c1;
        if (perf_cycles != 32'(busy_cyc) || perf_tiles != 16'(c_tiles[i]) || perf_cycles != 32'(exp_cyc)) begin
            e_perf++;
            if (e_perf <= maxerr) $display("  [perf] cmd %0d (%s): perf_cycles %0d (busy cycles seen here %0d, formula %0d), perf_tiles %0d (expected %0d)",
                i, c_name[i], perf_cycles, busy_cyc, exp_cyc, perf_tiles, c_tiles[i]);
        end
    endfunction

    // ---------------------------------------------------------------- monitor
    always @(posedge clk) begin
        if (running) begin
            // X on control outputs
            if ((^{cmd_ready, busy, done, err, opw_en, opn_en, rs_we, sa_start}) === 1'bx) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cycle %0d: X on a control output (cmd_ready %b busy %b done %b err %b opw_en %b opn_en %b rs_we %b sa_start %b)",
                    cycle, cmd_ready, busy, done, err, opw_en, opn_en, rs_we, sa_start);
            end

            // perf of the command that finished last cycle (read in the IDLE cycle after done)
            if (perf_pending) begin
                perf_pending = 1'b0;
                check_perf(cur);
            end

            // err belongs to the command accepted before this edge
            if (err === 1'b1) begin
                err_cnt_cmd++;
                fin_cnt++;
                last_progress = cycle;
            end

            if (busy === 1'b1 && cur >= 0) busy_cyc++;

            // reads
            if (opw_en === 1'b1 || opn_en === 1'b1) begin
                last_progress = cycle;
                if (opw_en !== opn_en) begin
                    e_proto++;
                    if (e_proto <= maxerr) $display("  [proto] cycle %0d: opw_en %b and opn_en %b differ", cycle, opw_en, opn_en);
                end
                if (cur < 0 || c_bad[cur]) begin
                    e_addr++;
                    if (e_addr <= maxerr) $display("  [addr] cycle %0d: read w=%0h n=%0h with no command running", cycle, opw_addr, opn_addr);
                end else begin
                    int j, tile, kk;
                    j = addr_ptr - c_off[cur];
                    if (addr_ptr >= c_off[cur] + c_tiles[cur] * c_k[cur] || addr_ptr >= n_addrs) begin
                        e_addr++;
                        if (e_addr <= maxerr) $display("  [addr] cycle %0d cmd %0d (%s): extra read #%0d w=%0h n=%0h (only %0d expected; kk >= K must not be read)",
                            cycle, cur, c_name[cur], j, opw_addr, opn_addr, c_tiles[cur] * c_k[cur]);
                    end else if ({16'(opw_addr), 16'(opn_addr)} !== addr_words[addr_ptr]) begin
                        tile = j / c_k[cur];
                        kk = j % c_k[cur];
                        e_addr++;
                        if (e_addr <= maxerr) $display("  [addr] cycle %0d cmd %0d (%s): read #%0d (tile ti=%0d tj=%0d, kk=%0d) got w=%0h n=%0h, expected w=%0h n=%0h",
                            cycle, cur, c_name[cur], j, tile / c_nb[cur], tile % c_nb[cur], kk, opw_addr, opn_addr, addr_words[addr_ptr][31:16], addr_words[addr_ptr][15:0]);
                    end
                    // bounds (T8)
                    if (opw_addr < c_lb[cur] || opw_addr >= c_lb[cur] + c_mb[cur] * c_kn[cur] ||
                        opn_addr < c_rb[cur] || opn_addr >= c_rb[cur] + c_nb[cur] * c_kn[cur]) begin
                        e_bound++;
                        if (e_bound <= maxerr) $display("  [bounds] cycle %0d cmd %0d (%s): read w=%0h n=%0h outside w [%0h, %0h) n [%0h, %0h)",
                            cycle, cur, c_name[cur], opw_addr, opn_addr, c_lb[cur], c_lb[cur] + c_mb[cur] * c_kn[cur], c_rb[cur], c_rb[cur] + c_nb[cur] * c_kn[cur]);
                    end
                end
                addr_ptr++;
                reads_cmd++;
            end

            // feed must be zero whenever the array is not sampling (T2)
            if (sa_in_ready !== 1'b1 && (sa_a_flat !== '0 || sa_b_flat !== '0)) begin
                e_proto++;
                if (e_proto <= maxerr) $display("  [proto] cycle %0d: sa_a_flat/sa_b_flat nonzero while sa_in_ready is low (a=%h b=%h)", cycle, sa_a_flat, sa_b_flat);
            end

            if (sa_start === 1'b1) begin
                last_progress = cycle;
                starts_cmd++;
                if (cur >= 0 && !c_bad[cur] && sa_num_tiles !== CHUNK_W'(c_t[cur])) begin
                    e_proto++;
                    if (e_proto <= maxerr) $display("  [proto] cycle %0d cmd %0d (%s): sa_num_tiles %0d, expected ceil(K/16)-1 = %0d", cycle, cur, c_name[cur], sa_num_tiles, c_t[cur]);
                end
            end

            // result writes
            if (rs_we === 1'b1) begin
                last_progress = cycle;
                rows_cmd++;
                if (cur < 0 || c_bad[cur] || rs_waddr < c_cb[cur] || rs_waddr >= c_cb[cur] + c_tiles[cur] * N) begin
                    e_bound++;
                    if (e_bound <= maxerr) $display("  [bounds] cycle %0d cmd %0d: write to %0h outside C's region [%0h, %0h)",
                        cycle, cur, rs_waddr, cur >= 0 ? c_cb[cur] : 0, cur >= 0 ? c_cb[cur] + c_tiles[cur] * N : 0);
                end else if (rs_wdata !== rs_exp[rs_waddr] && !bad_write_shown) begin
                    bad_write_shown = 1'b1;
                    $display("  [data] first bad write: cycle %0d cmd %0d (%s) rs[%0h] = %s (row_idx %0d)",
                        cycle, cur, c_name[cur], rs_waddr, rs_pos(cur, rs_waddr), sa_out_row_idx);
                    $display("         got      %s", fp32_row(rs_wdata));
                    $display("         expected %s", fp32_row(rs_exp[rs_waddr]));
                end
            end

            // done
            if (done === 1'b1) begin
                last_progress = cycle;
                done_cnt_cmd++;
                if (done_prev) begin
                    e_proto++;
                    if (e_proto <= maxerr) $display("  [proto] cycle %0d: done high for more than one cycle", cycle);
                end else begin
                    fin_cnt++;
                    perf_pending = 1'b1;
                end
            end
            done_prev = (done === 1'b1);

            // accept (last, so err/done above are charged to the previous command)
            if (cmd_valid === 1'b1 && cmd_ready === 1'b1) begin
                if (busy === 1'b1) begin
                    e_proto++;
                    if (e_proto <= maxerr) $display("  [proto] cycle %0d: cmd_ready and busy both high", cycle);
                end
                if (perf_pending) begin
                    perf_pending = 1'b0;
                    check_perf(cur);
                end
                finish_cmd(cur);
                cur = drv_idx;
                acc_cnt++;
                addr_ptr = c_off[cur];
                reads_cmd = 0;
                rows_cmd = 0;
                starts_cmd = 0;
                busy_cyc = 0;
                err_cnt_cmd = 0;
                done_cnt_cmd = 0;
                last_progress = cycle;
            end
        end
    end

    // ---------------------------------------------------------------- driver
    function automatic bit part_selected(string name);
        string pre;
        if (only_part.len() > 0) return name == only_part;
        if (suite == "all" || suite == "t8" || suite == "t9") return 1'b1;
        if (name == suite) return 1'b1;
        pre = {suite, "_p"};
        return name.len() > pre.len() && name.substr(0, pre.len() - 1) == pre;
    endfunction

    task automatic dump_state(string why);
        $display("  [hang] %s at cycle %0d: engine state %0d, busy %b, cmd_ready %b, sa_busy %b, sa_in_ready_next %b, rows written this cmd %0d, reads %0d",
            why, cycle, dut.state, busy, cmd_ready, sa_busy, sa_in_ready_next, rows_cmd, reads_cmd);
    endtask

    int total_fail, total_parts;

    task automatic run_part(string name);
        string base;
        int hung, d;
        base = {vecdir, "/", name};
        load_cmds({base, "_cmds.hex"});
        load_addrs({base, "_addr.hex"});
        load_names({base, ".txt"});
        decode_cmds();
        $readmemh({base, "_op.hex"}, u_opw.mem, 0, OP_DEPTH - 1);
        $readmemh({base, "_op.hex"}, u_opn.mem, 0, OP_DEPTH - 1);
        $readmemh({base, "_rs_exp.hex"}, rs_exp);
        $readmemh({vecdir, "/rs_init.hex"}, rs_mem);

        e_addr = 0;
        e_bound = 0;
        e_data = 0;
        e_proto = 0;
        e_perf = 0;
        bad_write_shown = 1'b0;
        cur = -1;
        acc_cnt = 0;
        fin_cnt = 0;
        perf_pending = 1'b0;
        done_prev = 1'b0;
        hung = 0;

        // reset, then let the array's reset synchronizers settle
        cmd_valid = 1'b0;
        rst_n = 1'b0;
        repeat (3) @(negedge clk);
        rst_n = 1'b1;
        repeat (4) @(negedge clk);
        running = 1'b1;

        // Commands back to back: the next one goes on the pins as soon as the
        // previous is taken, so cmd_valid stays high while the engine is busy (T7).
        for (int i = 0; i < n_cmds && !hung; i++) begin
            drv_idx = i;
            cmd_l_base = ADDR_W'(c_lb[i]);
            cmd_r_base = ADDR_W'(c_rb[i]);
            cmd_c_base = RS_ADDR_W'(c_cb[i]);
            cmd_m = DIM_W'(c_m[i]);
            cmd_n = DIM_W'(c_n[i]);
            cmd_k = DIM_W'(c_k[i]);
            cmd_valid = 1'b1;
            last_progress = cycle;
            while (acc_cnt <= i && cycle - last_progress < TIMEOUT) @(negedge clk);
            if (acc_cnt <= i) begin
                dump_state($sformatf("cmd %0d (%s) never accepted; cmd %0d still running", i, c_name[i], cur));
                hung = 1;
            end
        end
        cmd_valid = 1'b0;

        // wait for the last command to finish
        last_progress = cycle;
        while (!hung && fin_cnt < n_cmds && cycle - last_progress < TIMEOUT) @(negedge clk);
        if (!hung && fin_cnt < n_cmds) begin
            dump_state($sformatf("last cmd %0d (%s) never finished", cur, c_name[cur]));
            hung = 1;
        end
        repeat (4) @(negedge clk);
        if (perf_pending) begin
            perf_pending = 1'b0;
            check_perf(cur);
        end
        if (!hung) finish_cmd(cur);
        running = 1'b0;

        // whole result buffer
        for (int a = 0; a < RS_DEPTH; a++) begin
            if (rs_mem[a] !== rs_exp[a]) begin
                e_data++;
                if (e_data <= maxerr) begin
                    d = rs_owner(a);
                    if (d < 0)
                        $display("  [data] rs[%0h] (no command owns it, must stay DEADBEEF): got %s", a, fp32_row(rs_mem[a]));
                    else if (c_bad[d])
                        $display("  [data] rs[%0h] cmd %0d (%s) bad-command region, must stay DEADBEEF: got %s", a, d, c_name[d], fp32_row(rs_mem[a]));
                    else
                        $display("  [data] rs[%0h] cmd %0d (%s) %s: got %s expected %s", a, d, c_name[d],
                            rs_pos(d, a), fp32_row(rs_mem[a]), fp32_row(rs_exp[a]));
                end
            end
        end

        d = hung + e_addr + e_bound + e_data + e_proto + (perf_gate ? e_perf : 0);
        $display("%s %s (%0d cmds): addr %0d, bounds %0d, data %0d words, proto %0d, perf %0d%s%s",
            d ? "FAIL" : "PASS", name, n_cmds, e_addr, e_bound, e_data, e_proto, e_perf,
            perf_gate ? "" : " (not gated, use +PERF)", hung ? ", HUNG" : "");
        total_fail += (d != 0);
        total_parts++;
    endtask

    initial begin
        if (!$value$plusargs("VECDIR=%s", vecdir)) vecdir = "vectors/gemm";
        if (!$value$plusargs("SUITE=%s", suite)) suite = "all";
        if (!$value$plusargs("PART=%s", only_part)) only_part = "";
        if (!$value$plusargs("MAXERR=%d", maxerr)) maxerr = 5;
        if (!$value$plusargs("C0=%d", c0)) c0 = -1;
        if (!$value$plusargs("C1=%d", c1)) c1 = 0;
        perf_gate = $test$plusargs("PERF") || suite == "t9";
        begin
            string ir;
            if ($value$plusargs("INREADY=%s", ir)) in_ready_spec = (ir == "spec");
        end

        load_index();
        total_fail = 0;
        total_parts = 0;
        $display("tb_gemm_engine: suite %s, part '%s', vectors %s, N=%0d K=%0d OP_DEPTH=%0d RS_DEPTH=%0d", suite,
            only_part, vecdir, N, K, OP_DEPTH, RS_DEPTH);
        if (in_ready_spec) $display("in_ready: per spec section 8, built from controller state (+INREADY=spec)");
        else $display("in_ready: sa_in_ready_next = array in_ready_next port, sa_in_ready = it delayed 1 cycle");
        for (int p = 0; p < n_parts; p++) begin
            if (part_selected(part_names[p])) run_part(part_names[p]);
        end
        if (total_parts == 0)
            $display("FAIL: no parts match +SUITE=%s +PART=%s", suite, only_part);
        else if (total_fail == 0)
            $display("PASS: gemm_engine %s, %0d part(s), c0 = %0d, c1 = %0d", suite, total_parts, c0, c1);
        else
            $display("FAIL: gemm_engine %s, %0d of %0d part(s) failed", suite, total_fail, total_parts);
        $finish;
    end
endmodule
