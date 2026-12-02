`timescale 1ns/1ps

// One processing element: signed INT8 operands, INT16 product and wrapping accumulator.
module os_pe_raw(input clk, rst, clear, en, input signed[7 : 0] a, w, input av, wv, output reg signed[7 : 0] ao, wo, output reg avo, wvo, output reg signed[15 : 0] acc);
    (* use_dsp = "yes" *) wire signed[15 : 0] product;
    assign product = a * w;
    always @ (posedge clk) begin
        if (rst || clear) begin
            ao <= 0;
            wo <= 0;
            avo <= 0;
            wvo <= 0;
            acc <= 0;
        end else if (en) begin
            ao <= a;
            wo <= w;
            avo <= av;
            wvo <= wv;
            if (av && wv) acc <= acc + product;
        end
    end
endmodule

// 2 x 2 mesh: activations move right, weights move down; accumulators remain local.
module os_array_raw(input clk, rst, clear, en, input[15 : 0] ain, win, input[1 : 0] av, wv, output[63 : 0] accum);
    wire[7 : 0] a[0 : 5], w[0 : 5];
    wire va[0 : 5], vw[0 : 5];
    genvar r, c;

    // Row-major accumulator packing: PE (r,c) occupies bits 16*(2*r+c) +: 16.
    generate
        for (r = 0; r < 2; r = r + 1) begin : GEN_ROW
            assign a[r * 3] = ain[r * 8 +: 8];
            assign va[r * 3] = av[r];
            for (c = 0; c < 2; c = c + 1) begin : GEN_COL
                os_pe_raw pe_inst(clk, rst, clear, en, a[r * 3 + c], w[r * 2 + c], va[r * 3 + c], vw[r * 2 + c], a[r * 3 + c + 1], w[(r + 1) * 2 + c], va[r * 3 + c + 1], vw[(r + 1) * 2 + c], accum[(r * 2 + c) * 16 +: 16]);
            end
        end
        for (c = 0; c < 2; c = c + 1) begin : GEN_W
            assign w[c] = win[c * 8 +: 8];
            assign vw[c] = wv[c];
        end
    endgenerate
endmodule
