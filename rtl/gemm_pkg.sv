`ifndef GEMM_PKG_SV
`define GEMM_PKG_SV

`timescale 1ns/1ps
// Compile sa_pkg.sv before this file: RS_WORD_W uses sa_pkg::N.
package gemm_pkg;
    import sa_pkg::*;
    // Op buffer
    parameter int OP_DEPTH = 1024;
    parameter int WORD_W = 64; // Memory will be 64 x 1024. Each word holds 4 bf16 values
    parameter int ADDR_W = $clog2(OP_DEPTH); // operand-buffer address width (spec "OA"); Config B needs OP_DEPTH >= 2336 -> 12 bits
    parameter int BUFFER_WORD_W = 128; // 4 x fp32

    // Result buffer limits
    parameter int RS_DEPTH = 1024; // Config B needs 912 words
    parameter int RS_ADDR_W = $clog2(RS_DEPTH); // spec "RA"
    parameter int RS_WORD_W = sa_pkg::N * 32; // N FP32 values per word

    // Command limits
    parameter int MAX_K = 256; // largest reduction length
    parameter int DIM_W = $clog2(MAX_K + 1); // 9 bits: holds 1..256 for cmd_m/n/k
    // sa_num_tiles = chunks - 1, and chunks is at most ceil(MAX_K/16)
    parameter int CHUNK_W = $clog2((MAX_K + 15) / 16); // 4 bits: holds T = 0..15
    parameter int CHUNK_LEN = K;
    parameter int STEP_W = $clog2(CHUNK_LEN);
endpackage
`endif
