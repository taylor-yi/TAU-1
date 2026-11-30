`ifndef SA_PKG_SV
`define SA_PKG_SV

`timescale 1ns/1ps

package sa_pkg;
    // Override at compile time with +define+SA_K=4 (Verilator/Icarus: -DSA_K=4)
`ifdef SA_N
    parameter int N = `SA_N;
`else
    parameter int N = 4; // Square dimension of systolic array
`endif
`ifdef SA_K
    parameter int K = `SA_K;
`else
    parameter int K = 16; // Reduction length, essentially how many units are we passing in from the left side
`endif

endpackage
`endif