`timescale 1ns/1ps

// Output-stationary PE. Arithmetic wraps at 16 bits, as in the baseline.
module os_pe_raw(
    input clk, rst, clear, en,
    input signed [7:0] a, w,
    input av, wv,
    output reg signed [7:0] ao, wo,
    output reg avo, wvo,
    output reg signed [15:0] acc
);
    (* use_dsp = "yes" *) wire signed [15:0] product;
    assign product = a * w;

    always @(posedge clk) begin
        if (rst || clear) begin
            ao <= 0;
            wo <= 0;
            avo <= 0;
            wvo <= 0;
            acc <= 0;
        end else if (en) begin
            // Forward operands and their valid flags by one enabled cycle.
            ao <= a;
            wo <= w;
            avo <= av;
            wvo <= wv;

            // Keep the partial sum local; invalid operands do not accumulate.
            if (av && wv)
                acc <= acc + product;
        end
    end
endmodule

// Rectangular OS mesh. Default dimensions preserve the existing LeNet interface.
// The caller must skew row r and column c inputs by r and c enabled cycles.
module os_array_raw #(
    parameter ROWS = 2,
    parameter COLS = 2
)(
    input clk, rst, clear, en,
    input [ROWS*8-1:0] ain,
    input [COLS*8-1:0] win,
    input [ROWS-1:0] av,
    input [COLS-1:0] wv,
    output [ROWS*COLS*16-1:0] accum
);
    // Horizontal links include the left boundary and rightmost PE output.
    wire [7:0] a [0:ROWS*(COLS+1)-1];
    wire va [0:ROWS*(COLS+1)-1];

    // Vertical links include the top boundary and bottommost PE output.
    wire [7:0] w [0:(ROWS+1)*COLS-1];
    wire vw [0:(ROWS+1)*COLS-1];
    genvar r, c;

    generate
        for (r = 0; r < ROWS; r = r + 1) begin : GEN_ROW
            assign a[r*(COLS+1)] = ain[r*8 +: 8];
            assign va[r*(COLS+1)] = av[r];

            for (c = 0; c < COLS; c = c + 1) begin : GEN_COL
                // Row-major packing: PE(r,c) occupies 16*(r*COLS+c) +: 16.
                os_pe_raw pe_inst(
                    .clk(clk), .rst(rst), .clear(clear), .en(en),
                    .a(a[r*(COLS+1)+c]), .w(w[r*COLS+c]),
                    .av(va[r*(COLS+1)+c]), .wv(vw[r*COLS+c]),
                    .ao(a[r*(COLS+1)+c+1]), .wo(w[(r+1)*COLS+c]),
                    .avo(va[r*(COLS+1)+c+1]), .wvo(vw[(r+1)*COLS+c]),
                    .acc(accum[(r*COLS+c)*16 +: 16])
                );
            end
        end
        for (c = 0; c < COLS; c = c + 1) begin : GEN_W
            assign w[c] = win[c*8 +: 8];
            assign vw[c] = wv[c];
        end
    endgenerate
endmodule
