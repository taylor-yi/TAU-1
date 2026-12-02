// Top-level test for tiled K accumulation (rtl/systolic_array_top.sv).
//
// Runs every job in tb/vectors/top_jobs.txt back to back, with no reset in
// between, and checks the drained 4x4 FP32 tile bit for bit against the exact
// RNE reference (gen_top_vectors.py). A job with num_tiles = T reduces over
// K_total = K * (T + 1), fed as T + 1 chunks of K columns.
//
// Feeding schedule (there is no ready handshake yet, so the bench follows the
// controller's fixed timing): starting the first LOAD cycle after start,
// each pass is K cycles of data then 2N cycles of zeros
// (the last N-1 LOAD cycles plus N+1 COMPUTE cycles), and the next pass's LOAD
// begins right after. If an `in_ready` output is added later, feed on that instead.
`timescale 1ns/1ps
module tb_systolic_array_top import sa_pkg::*; ;
    localparam int MAX_TILES = 16;
    localparam int MAX_K     = K * MAX_TILES;
    localparam int PASS_CYC  = K + 2 * N;

    logic clk = 1'b0, rst_n = 1'b0, start = 1'b0;
    logic [3:0] num_tiles = '0;
    logic [N*16-1:0] a_flat = '0, b_flat = '0;
    logic [N*32-1:0] out_row;
    logic out_valid, busy, done;
    logic [$clog2(N)-1:0] out_row_idx;

    systolic_array_top dut (
        .clk(clk), .rst_n(rst_n), .start(start), .num_tiles(num_tiles),
        .a_flat(a_flat), .b_flat(b_flat),
        .out_row(out_row), .out_valid(out_valid), .out_row_idx(out_row_idx),
        .busy(busy), .done(done)
    );

    always #5 clk = ~clk;

    logic [15:0] A [N][MAX_K];
    logic [15:0] B [MAX_K][N];
    logic [31:0] C_exp [N][N];
    logic [31:0] C_got [N][N];
    logic [N-1:0] row_seen;
    integer rows_this_job;

    // Collect drained rows whenever they appear.
    always @(posedge clk) begin
        if (out_valid) begin
            rows_this_job <= rows_this_job + 1;
            row_seen[out_row_idx] <= 1'b1;
            for (int j = 0; j < N; j++)
                C_got[out_row_idx][j] <= out_row[32*j +: 32];
        end
    end

    string  path, name;
    integer busy_dropped, fd, n, job, total_err, job_err, kt, nt, busy_start, cycles, limit;
    logic [31:0] t;
    reg [8*256-1:0] lbuf;

    task automatic read_hex(output logic [31:0] v);
        integer r;
        r = $fscanf(fd, "%h", v);
    endtask

    initial begin
        if (!$value$plusargs("VEC=%s", path)) path = "vectors/top_jobs_k16.txt";
        fd = $fopen(path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %s (run gen_top_vectors.py first)", path);
            $finish;
        end

        repeat (3) @(posedge clk);
        rst_n = 1'b1;                      // active-low reset released
        repeat (4) @(posedge clk);         // let the reset synchronizers settle

        job = 0;
        total_err = 0;
        while (!$feof(fd)) begin
            // "// job name" line, then num_tiles and start_while_busy
            lbuf = '0;
            n = $fgets(lbuf, fd);
            name = $sformatf("%0s", lbuf);
            if (n != 0 && name.len() >= 2 && name.substr(0, 1) == "//") begin
                n = $fscanf(fd, "%h %h\n", nt, busy_start);
                kt = K * (nt + 1);
                for (int i = 0; i < N; i++) for (int k = 0; k < kt; k++) begin read_hex(t); A[i][k] = t[15:0]; end
                for (int k = 0; k < kt; k++) for (int j = 0; j < N; j++) begin read_hex(t); B[k][j] = t[15:0]; end
                for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) begin read_hex(t); C_exp[i][j] = t; end

                // Kick off the job.
                @(negedge clk);
                if (busy) $display("  note: job %0d starting while busy is still high", job);
                rows_this_job = 0;
                row_seen = '0;
                num_tiles = nt[3:0];
                start = 1'b1;
                @(negedge clk);
                start = 1'b0;

                busy_dropped = 0;
                // Feed nt+1 chunks on the controller's fixed schedule.
                for (int p = 0; p <= nt; p++) begin
                    for (int c = 0; c < PASS_CYC; c++) begin
                        if (!busy && !busy_dropped) begin
                            $display("  ERROR job %0d: busy dropped during pass %0d of %0d (passes ended early)", job, p, nt + 1);
                            busy_dropped = 1;
                        end
                        for (int i = 0; i < N; i++) begin
                            a_flat[16*i +: 16] = (c < K) ? A[i][K*p + c] : 16'h0000;
                            b_flat[16*i +: 16] = (c < K) ? B[K*p + c][i] : 16'h0000;
                        end
                        // Pulse start mid-run for the "start while busy" job: it must be ignored.
                        start = (busy_start != 0 && p == 0 && c == K / 2);
                        @(negedge clk);
                    end
                end
                start = 1'b0;
                a_flat = '0;
                b_flat = '0;

                // Wait for done, then one more cycle for the last row (out_valid lags drain by one).
                cycles = 0;
                limit = 4 * N + 20;
                while (!done && cycles < limit) begin @(negedge clk); cycles++; end
                repeat (2) @(negedge clk);

                job_err = busy_dropped;
                if (!done) begin
                    $display("  ERROR job %0d: done never rose", job);
                    job_err++;
                end
                if (busy) begin
                    $display("  ERROR job %0d: still busy after done (extra passes?)", job);
                    job_err++;
                end
                if (rows_this_job != N || row_seen != '1) begin
                    $display("  ERROR job %0d: drained %0d rows, rows seen %b (expected %0d, all)", job, rows_this_job, row_seen, N);
                    job_err++;
                end
                for (int i = 0; i < N; i++)
                    for (int j = 0; j < N; j++)
                        if (C_got[i][j] !== C_exp[i][j]) begin
                            if (job_err < 6)
                                $display("  C[%0d][%0d] = %h, expected %h", i, j, C_got[i][j], C_exp[i][j]);
                            job_err++;
                        end
                $display("%s job %0d (num_tiles=%0d, K=%0d): %s", job_err ? "FAIL" : "ok  ", job, nt, kt, name.substr(3, name.len() - 2));
                total_err += job_err;
                job++;
            end
        end
        $fclose(fd);

        if (job == 0)
            $display("FAIL: no jobs read from %s", path);
        else if (total_err == 0)
            $display("PASS: systolic_array_top, %0d jobs", job);
        else
            $display("FAIL: systolic_array_top, %0d errors across %0d jobs", total_err, job);
        $finish;
    end

    // Global watchdog.
    initial begin
        #(10 * 200000);
        $display("FAIL: watchdog timeout");
        $finish;
    end
endmodule
