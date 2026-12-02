`define GEM_PKG
`ifndef GEMM_PKG

`timescale 1ns/1ps
package gemm_pkg;
    parameter int OP_DEPTH = 1024;
    parameter int WORD_W = 64; // Memory will be 64 x 1024. Each word holds 4 bf16 values
    parameter int ADDR_W = $clog2(OP_DEPTH);
    parameter int BUFFER_WORD_W = 128; // 4 x fp32
endpackage
`endif
