`timescale 1ns/1ps
module systolic_array_top 
import sa_pkg::*;
import gemm_pkg::*; (
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic [CHUNK_W - 1:0] num_tiles, // 0 is off, accumulate like normal, 1 is tile mode until end signal received.
    // input logic end_tile,
    input logic [N*16-1:0] a_flat,
    input logic [N*16-1:0] b_flat,
    output logic [N*32-1:0] out_row,
    output logic out_valid,
    output logic [$clog2(N)-1:0] out_row_idx,
    output logic busy,
    output logic in_ready_next, // signals that a new tile can come in
    output logic done
);
    logic load_en, array_en, array_clear, drain_en;
    logic [N*16-1:0] a_skewed, b_skewed;
    logic [N*32-1:0] result_raw;

    logic [N-1:0] rst_row;
    logic rst_core;

    genvar r;
    generate
        for (r = 0; r < N; r++) begin
            reset_sync u_rst (.clk(clk), .rst_in(rst_n), .rst_out(rst_row[r]));
        end
    endgenerate

    reset_sync u_rst_core (.clk(clk), .rst_in(rst_n), .rst_out(rst_core));

    controller u_ctrl (
        .clk         (clk),
        .rst_n       (rst_core),
        .start       (start),
        .num_tiles   (num_tiles),
        .load_en     (load_en),
        .array_en    (array_en),
        .array_clear (array_clear),
        .drain_en    (drain_en),
        .done        (done),
        .in_ready_next(in_ready_next),
        .busy        (busy)
    );

    mem_interface u_mem (
        .clk         (clk),
        .rst_n       (rst_core),
        .load_en     (load_en),
        .drain_en    (drain_en),
        .a_flat      (a_flat),
        .b_flat      (b_flat),
        .a_skewed    (a_skewed),
        .b_skewed    (b_skewed),
        .result_in   (result_raw),
        .out_row     (out_row),
        .out_valid   (out_valid),
        .out_row_idx (out_row_idx)
    );

    array u_array (
        .clk        (clk),
        .rst_n      (rst_row),
        .en         (array_en),
        .clear      (array_clear),
        .drain_en   (drain_en),
        .a_in       (a_skewed),
        .b_in       (b_skewed),
        .result_out (result_raw)
    );
endmodule
