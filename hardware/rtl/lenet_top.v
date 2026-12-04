`timescale 1ns/1ps
module lenet_top #(parameter BIASES_FILE = "../../software/data/biases.mem", SHIFTS_FILE = "../../software/data/shifts.mem")(input wire clk, rst, start, input wire image_we, input wire[9 : 0] image_addr, input wire[7 : 0] image_data, output reg busy, done, output reg[3 : 0] prediction, output wire mem_req, output wire[23 : 0] mem_addr, input wire mem_ready, mem_done, input wire[15 : 0] mem_data);

    // Controller states: setup, weight loading, MAC scheduling, pooling and classification.
    localparam IDLE = 0, SETUP = 1, CLEAR = 2, RUN = 3, STORE = 4, POOL = 5, ARGMAX = 6, FINISH = 7, FETCH = 8, POOL_B = 9, POOL_WRITE = 10, ARG_FETCH = 11;
    reg[3 : 0] state;
    localparam LOAD_REQ = 12, LOAD_WAIT = 13, FETCH_B = 14;
    reg[9 : 0] load_idx;
    assign mem_req =(state == LOAD_REQ);
    assign mem_addr = {9'b0, wbase[15 : 1]} + load_idx;

    // Layer geometry and tile traversal counters.
    reg[2 : 0] layer;
    reg[9 : 0] np, nk, p, t;
    reg[7 : 0] oc, f;
    reg[5 : 0] iw, ow, ks;
    reg[10 : 0] plane;
    reg[15 : 0] wb, wbase;
    reg[7 : 0] bb;
    reg[12 : 0] obase, pbase, kbase, kprev, kprev2, kprev3, channelbase, rowbase;
    reg[5 : 0] px, kx, ky;
    reg[3 : 0] s;
    reg[10 : 0] pi, pool_count;
    reg[5 : 0] poolx, pooly;
    reg[12 : 0] poolbase;
    reg[3 : 0] j;
    reg src;
    reg signed[7 : 0] best, poolmax;

    // Local weight cache: 800 words hold four filters of up to 400 bytes each.
    (* ram_style = "block" *) reg[15 : 0] weights[0 : 799];
    reg signed[15 : 0] biases[0 : 235];
    reg[4 : 0] shifts[0 : 4];
    initial begin
        $readmemh(BIASES_FILE, biases);
        $readmemh(SHIFTS_FILE, shifts);
    end
    reg[10 : 0] wa0, wa1;
    reg[15 : 0] word0, word1;
    reg byte0, byte1;
    wire[7 : 0] wd0 = byte0 ? word0[15 : 8] : word0[7 : 0];
    wire[7 : 0] wd1 = byte1 ? word1[15 : 8] : word1[7 : 0];
    always @ (posedge clk) if (state == LOAD_WAIT && mem_done) weights[load_idx] <= mem_data;
    reg[3 : 0] av, wv;
    reg[15:0] a_first, w_first;
    wire [2:0] tile_rows = (ow - px >= 4) ? 3'd4 : ow - px;
    wire [10:0] load_words = (oc - f >= 4) ? ({1'b0,nk} << 1) : nk;
    reg[12 : 0] a0, a1, wraddr;
    reg[7 : 0] wrdata;
    reg re0, re1, we0, we1;
    wire[7 : 0] m00, m01, m10, m11;
    wire[7 : 0] rd0 = src ? m10 : m00, rd1 = src ? m11 : m01;
    wire signed[7 : 0] pd0 = src ? m00 : m10, pd1 = src ? m01 : m11;
    wire signed[7 : 0] pairmax =(pd0 > pd1) ? pd0 : pd1;
    wire[31 : 0] ain = {rd1, rd0, a_first}, win = {wd1, wd0, w_first};
    wire[255 : 0] accum;

    // Fixed-point postprocessing: 16-bit wrapping bias addition, arithmetic shift, optional ReLU and INT8 saturation.
    function[7 : 0] post;
    input signed[15 : 0] a, b;
    input[4 : 0] sh;
    input relu;
    reg signed[15 : 0] z;
    begin
        z = a + b;
        z = z >>> sh;
        if (relu && z < 0) post = 0;
        else if (z > 127) post = 127;
        else if (z < - 128) post = 8'h80;
        else post = z[7 : 0];
    end
endfunction

// Shared 4 x 4 output-stationary compute array.
os_array_raw #(.ROWS(4), .COLS(4)) array_inst(.clk(clk),.rst(rst),.clear(state == CLEAR),.en(state == RUN),.ain(ain),.win(win),.av(av),.wv(wv),.accum(accum));
feature_ram #(.DEPTH(1176),.AW(11)) mem0(.clk(clk),.re(re0),.a0(a0),.a1(a1),.q0(m00),.q1(m01),.we(we0),.wa(wraddr),.d(wrdata));
feature_ram #(.DEPTH(4704),.AW(13)) mem1(.clk(clk),.re(re1),.a0(a0),.a1(a1),.q0(m10),.q1(m11),.we(we1),.wa(wraddr),.d(wrdata));

// Combinational address and control generation.
always @ * begin
    wa0 = 0;
    wa1 = 0;
    if (state == FETCH_B) begin
        if (t >= 2 && t-2 < nk && f+2 < oc) wa0 = 2*nk+t-2;
        if (t >= 3 && t-3 < nk && f+3 < oc) wa1 = 3*nk+t-3;
    end else begin
        if (t < nk && f < oc) wa0 = t;
        if (t >= 1 && t-1 < nk && f+1 < oc) wa1 = nk+t-1;
    end
end
// Two synchronous read phases; capture the first pair before the second arrives.
always @(posedge clk) begin
    if (state == FETCH || state == FETCH_B) begin
        word0 <= weights[wa0[10:1]];
        word1 <= weights[wa1[10:1]];
        byte0 <= wa0[0];
        byte1 <= wa1[0];
    end
    if (state == FETCH) begin
        wv[0] <= t < nk && f < oc;
        wv[1] <= t >= 1 && t-1 < nk && f+1 < oc;
        av[0] <= t < nk && tile_rows > 0;
        av[1] <= t >= 1 && t-1 < nk && tile_rows > 1;
    end
    if (state == FETCH_B) begin
        a_first <= {rd1,rd0};
        w_first <= {wd1,wd0};
        wv[2] <= t >= 2 && t-2 < nk && f+2 < oc;
        wv[3] <= t >= 3 && t-3 < nk && f+3 < oc;
        av[2] <= t >= 2 && t-2 < nk && tile_rows > 2;
        av[3] <= t >= 3 && t-3 < nk && tile_rows > 3;
    end
end
always @ * begin
    a0 = 0;
    a1 = 0;
    wraddr = 0;
    wrdata = 0;
    re0 = 0;
    re1 = 0;
    we0 = 0;
    we1 = 0;
    case (state)
        IDLE : begin
            we0 = image_we;
            wraddr = {3'b0, image_addr};
            wrdata = image_data;
        end
        FETCH : begin
            a0 = (t < nk) ? pbase + kbase : 0;
            a1 = (t >= 1 && t-1 < nk && tile_rows > 1) ? pbase + 1 + kprev : 0;
            re0 = ! src;
            re1 = src;
        end
        FETCH_B : begin
            a0 = (t >= 2 && t-2 < nk && tile_rows > 2) ? pbase + 2 + kprev2 : 0;
            a1 = (t >= 3 && t-3 < nk && tile_rows > 3) ? pbase + 3 + kprev3 : 0;
            re0 = !src;
            re1 = src;
        end
        STORE : if (s[3:2] < tile_rows && f + s[1:0] < oc) begin
            wraddr = obase +((s[1] ? (np << 1) : 0) + (s[0] ? np : 0)) + p + s[3:2];
            wrdata = post(accum[s * 16 +: 16], biases[bb + f + s[1:0]], shifts[layer], layer != 4);
            we0 = src;
            we1 = ! src;
        end
        POOL, POOL_B : begin
            a0 = poolbase +((state == POOL_B) ? ow : 0);
            a1 = a0 + 1;
            re0 = src;
            re1 = ! src;
        end
        POOL_WRITE : begin
            wraddr = pi;
            wrdata =(poolmax > pairmax) ? poolmax : pairmax;
            we0 = ! src;
            we1 = src;
        end
        ARG_FETCH : begin
            a0 = j;
            re0 = src;
            re1 = ! src;
        end
        default : begin
        end
    endcase
    if (rst) begin
        we0 = 0;
        we1 = 0;
    end
end
always @ (posedge clk) begin
    if (rst) begin
        state <= IDLE;
        busy <= 0;
        done <= 0;
        prediction <= 0;
        layer <= 0;
        src <= 0;
    end else begin
        done <= 0;
        case (state)
            IDLE : if (start) begin
                busy <= 1;
                layer <= 0;
                src <= 0;
                state <= SETUP;
            end
            SETUP : begin
                p <= 0;
                f <= 0;
                pbase <= 0;
                px <= 0;
                obase <= 0;
                case (layer)
                    0 : begin
                        iw <= 32;
                        ow <= 28;
                        ks <= 5;
                        plane <= 1024;
                        np <= 784;
                        nk <= 25;
                        oc <= 6;
                        wb <= 0;
                        wbase <= 0;
                        bb <= 0;
                        pool_count <= 1176;
                    end
                    1 : begin
                        iw <= 14;
                        ow <= 10;
                        ks <= 5;
                        plane <= 196;
                        np <= 100;
                        nk <= 150;
                        oc <= 16;
                        wb <= 150;
                        wbase <= 150;
                        bb <= 6;
                        pool_count <= 400;
                    end
                    2 : begin
                        iw <= 1;
                        ow <= 1;
                        ks <= 1;
                        plane <= 1;
                        np <= 1;
                        nk <= 400;
                        oc <= 120;
                        wb <= 2550;
                        wbase <= 2550;
                        bb <= 22;
                    end
                    3 : begin
                        iw <= 1;
                        ow <= 1;
                        ks <= 1;
                        plane <= 1;
                        np <= 1;
                        nk <= 120;
                        oc <= 84;
                        wb <= 50550;
                        wbase <= 50550;
                        bb <= 142;
                    end
                    4 : begin
                        iw <= 1;
                        ow <= 1;
                        ks <= 1;
                        plane <= 1;
                        np <= 1;
                        nk <= 84;
                        oc <= 10;
                        wb <= 60630;
                        wbase <= 60630;
                        bb <= 226;
                    end
                endcase
                load_idx <= 0;
                state <= LOAD_REQ;
            end
            LOAD_REQ : if (mem_ready) state <= LOAD_WAIT;
            LOAD_WAIT : if (mem_done) begin
                if (load_idx == load_words - 1) state <= CLEAR;
                else begin
                    load_idx <= load_idx + 1;
                    state <= LOAD_REQ;
                end
            end
            CLEAR : begin
                t <= 0;
                kbase <= 0;
                kprev <= 0;
                kprev2 <= 0;
                kprev3 <= 0;
                channelbase <= 0;
                rowbase <= 0;
                kx <= 0;
                ky <= 0;
                state <= FETCH;
            end
            FETCH : state <= FETCH_B;
            FETCH_B : state <= RUN;
            RUN : if (t == nk + 5) begin
                s <= 0;
                state <= STORE;
            end else begin
                t <= t + 1;
                kprev <= kbase;
                kprev2 <= kprev;
                kprev3 <= kprev2;
                if (kx + 1 < ks) begin
                    kx <= kx + 1;
                    kbase <= kbase + 1;
                end else begin
                    kx <= 0;
                    if (ky + 1 < ks) begin
                        ky <= ky + 1;
                        rowbase <= rowbase + iw;
                        kbase <= rowbase + iw;
                    end else begin
                        ky <= 0;
                        channelbase <= channelbase + plane;
                        rowbase <= channelbase + plane;
                        kbase <= channelbase + plane;
                    end
                end
                state <= FETCH;
            end
            STORE : if (s != 15) s <= s + 1;
            else if (p + tile_rows < np) begin
                p <= p + tile_rows;
                if (px + tile_rows >= ow) begin
                    px <= 0;
                    pbase <= pbase + iw - ow + tile_rows;
                end else begin
                    px <= px + tile_rows;
                    pbase <= pbase + tile_rows;
                end
                state <= CLEAR;
            end else if (f + 4 < oc) begin
                p <= 0;
                px <= 0;
                pbase <= 0;
                f <= f + 4;
                wbase <= wbase + (nk << 2);
                obase <= obase + (np << 2);
                load_idx <= 0;
                state <= LOAD_REQ;
            end else if (layer < 2) begin
                pi <= 0;
                poolbase <= 0;
                poolx <= 0;
                pooly <= 0;
                state <= POOL;
            end else if (layer == 4) begin
                j <= 0;
                best <= 8'h80;
                prediction <= 0;
                state <= ARG_FETCH;
            end else begin
                src <= ! src;
                layer <= layer + 1;
                state <= SETUP;
            end
            POOL : state <= POOL_B;
            POOL_B : begin
                poolmax <= pairmax;
                state <= POOL_WRITE;
            end
            POOL_WRITE : if (pi == pool_count - 1) begin
                layer <= layer + 1;
                state <= SETUP;
            end else begin
                pi <= pi + 1;
                if (poolx + 2 >= ow) begin
                    poolx <= 0;
                    poolbase <= poolbase + ow + 2;
                end else begin
                    poolx <= poolx + 2;
                    poolbase <= poolbase + 2;
                end
                state <= POOL;
            end
            ARG_FETCH : state <= ARGMAX;
            ARGMAX : begin
                if (j == 0 || pd0 > best) begin
                    best <= pd0;
                    prediction <= j;
                end
                if (j == 9) state <= FINISH;
                else begin
                    j <= j + 1;
                    state <= ARG_FETCH;
                end
            end
            FINISH : begin
                busy <= 0;
                done <= 1;
                state <= IDLE;
            end
            default : state <= IDLE;
        endcase
    end
end
endmodule
// Port A is multiplexed between read and write; port B is read-only.

// Synchronous feature storage; preserve the original read/write behavior for BRAM inference.
module feature_ram #(parameter DEPTH = 4704, AW = 13)(input clk, re, input[12 : 0] a0, a1, output reg[7 : 0] q0, q1, input we, input[12 : 0] wa, input[7 : 0] d);
(* ram_style = "block" *) reg[7 : 0] mem[0 : DEPTH - 1];
wire[AW - 1 : 0] pa = we ? wa[AW - 1 : 0] : a0[AW - 1 : 0];
always @ (posedge clk) if (we || re) begin
    if (we) mem[pa] <= d;
    q0 <= mem[pa];
end
always @ (posedge clk) if (re) q1 <= mem[a1[AW - 1 : 0]];
endmodule
