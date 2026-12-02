`timescale 1ns/1ps
module tb_only_gemm_block_ram import gemm_pkg::*; (
    input logic clk, rst_n,
    input logic wr_en,
    input logic rd_en,
    input logic [ADDR_W - 1:0] addr,
    input logic [WORD_W - 1:0] wr_data,
    output logic [WORD_W - 1:0] rd_data
);

    logic [WORD_W - 1:0] mem [OP_DEPTH - 1:0];

    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            rd_data <= '0;
        end else begin
            if(wr_en && !rd_en) begin
                mem[addr] <= wr_data;
            end else if(rd_en && !wr_en) begin
                rd_data <= mem[addr];
            end
        end
    end

endmodule