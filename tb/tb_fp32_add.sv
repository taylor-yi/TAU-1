// Unit test for rtl/fp32_add.sv (RNE, flush to zero, overflow to Inf).
// Vectors: tb/vectors/fp32_add_rne.txt, one "<a> <b> <expected>" hex line each,
// made by gen_fp32_add_vectors.py from the exact reference in rne_ref.py.
// The first 28 lines are directed edge cases (ties, carry-out, overflow,
// cancellation, far-shift sticky, FTZ, Inf/NaN); the rest are random.
`timescale 1ns/1ps
module tb_fp32_add;
    logic [31:0] a, b, result;
    logic [31:0] expected;

    fp32_add dut (.a(a), .b(b), .result(result));

    string  path;
    integer fd, n, line, errors;

    initial begin
        if (!$value$plusargs("VEC=%s", path)) path = "vectors/fp32_add_rne.txt";
        fd = $fopen(path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %s (run gen_fp32_add_vectors.py first)", path);
            $finish;
        end

        line = 0;
        errors = 0;
        n = 3;
        while (!$feof(fd) && n == 3) begin
            n = $fscanf(fd, "%h %h %h\n", a, b, expected);
            if (n == 3) begin
            line++;
            #1;
            if (result !== expected) begin
                errors++;
                if (errors <= 20)
                    $display("MISMATCH line %0d: %h + %h = %h, expected %h%s",
                             line, a, b, result, expected,
                             (line <= 28) ? "  (directed case, see gen_fp32_add_vectors.py)" : "");
            end
            end
        end
        $fclose(fd);

        if (line == 0)
            $display("FAIL: no vectors read from %s", path);
        else if (errors == 0)
            $display("PASS: fp32_add, %0d vectors", line);
        else
            $display("FAIL: fp32_add, %0d of %0d vectors mismatched", errors, line);
        $finish;
    end
endmodule
