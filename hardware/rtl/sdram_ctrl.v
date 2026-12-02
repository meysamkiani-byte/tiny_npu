`timescale 1ns/1ps
// 50 MHz, single word, closed-page, CAS latency 3. Clock forwarded inverted.

// Single-word SDRAM interface. Requests are accepted when ready; done marks completion.
module sdram_ctrl(input clk, rst, input req, wr, input[23 : 0] addr, input[15 : 0] wdata, output reg[15 : 0] rdata, output ready, output reg done, output reg initialized, output s_clk, output s_cke, output reg s_ncs, s_nras, s_ncas, s_nwe, output reg[12 : 0] s_a, output reg[1 : 0] s_ba, output[1 : 0] s_dqm, inout[15 : 0] s_db);
    assign s_clk = ~ clk;
    assign s_cke = 1'b1;
    assign s_dqm = 2'b00;
    reg[15 : 0] dq;
    reg drive;
    assign s_db = drive ? dq : 16'hzzzz;
    localparam INIT = 0, IP = 1, IR1 = 2, IR2 = 3, IM = 4, IDLE = 5, ACT = 6, COL = 7, READ = 8, PRE = 9, COMP = 10, REF = 11;
    reg[3 : 0] state;
    reg[15 : 0] waitcnt;
    reg[8 : 0] refresh;
    reg[23 : 0] a;
    reg[15 : 0] d;
    reg w;

    // Refresh takes priority over accepting a new request.
    assign ready = initialized && state == IDLE && refresh < 350;
    // commands registered on rising system edge; SDRAM samples on falling edge.

    // Registered command sequencer: initialize, activate, read/write, precharge and refresh.
    always @ (posedge clk) begin
        if (rst) begin
            state <= INIT;
            waitcnt <= 10000;
            refresh <= 0;
            initialized <= 0;
            done <= 0;
            rdata <= 0;
            s_ncs <= 0;
            s_nras <= 1;
            s_ncas <= 1;
            s_nwe <= 1;
            s_a <= 0;
            s_ba <= 0;
            drive <= 0;
            dq <= 0;
            a <= 0;
            d <= 0;
            w <= 0;
        end else begin
            {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0111;
            drive <= 0;
            done <= 0;
            if (initialized && refresh < 511) refresh <= refresh + 1'b1;
            if (waitcnt != 0) waitcnt <= waitcnt - 1'b1;
            else case (state) INIT : begin
                {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0010;
                s_a <= 13'h400;
                waitcnt <= 2;
                state <= IP;
            end
            IP : begin
                {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0001;
                waitcnt <= 5;
                state <= IR1;
            end
            IR1 : begin
                {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0001;
                waitcnt <= 5;
                state <= IR2;
            end
            IR2 : begin
                {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0000;
                s_ba <= 0;
                s_a <= 13'h030;
                waitcnt <= 2;
                state <= IM;
            end
            IM : begin
                initialized <= 1;
                refresh <= 0;
                state <= IDLE;
            end
            IDLE : if (refresh >= 350) begin
                {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0001;
                refresh <= 0;
                waitcnt <= 5;
                state <= REF;
            end else if (req) begin
                a <= addr;
                d <= wdata;
                w <= wr;
                state <= ACT;
            end
            ACT : begin
                {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0011;
                s_ba <= a[23 : 22];
                s_a <= a[21 : 9];
                waitcnt <= 2;
                state <= COL;
            end
            COL : begin
                s_a <= {4'b0, a[8 : 0]};
                s_ba <= a[23 : 22];
                if (w) begin
                    {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0100;
                    drive <= 1;
                    dq <= d;
                    waitcnt <= 3;
                    state <= PRE;
                end else begin
                    {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0101;
                    waitcnt <= 3;
                    state <= READ;
                end
            end
            READ : begin
                rdata <= s_db;
                state <= PRE;
            end
            PRE : begin
                {s_ncs, s_nras, s_ncas, s_nwe} <= 4'b0010;
                s_a <= 13'h400;
                waitcnt <= 2;
                state <= COMP;
            end
            COMP : begin
                done <= 1;
                state <= IDLE;
            end
            REF : state <= IDLE;
            default : state <= INIT;
        endcase
    end
end
endmodule
