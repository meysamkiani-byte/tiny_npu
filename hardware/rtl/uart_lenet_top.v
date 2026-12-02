`timescale 1ns/1ps
module uart_lenet_top #(parameter BIASES_FILE = "../../software/data/biases.mem", parameter SHIFTS_FILE = "../../software/data/shifts.mem")(input wire clk, rst_n, uart_rx, output wire uart_tx, output s_clk, s_cke, s_ncs, s_nras, s_ncas, s_nwe, output[12 : 0] s_a, output[1 : 0] s_ba, s_dqm, inout[15 : 0] s_db);

    // UART bit period: 434 system clocks at 50 MHz, approximately 115200 baud.
    localparam N = 434;

    // RX synchronizer and 8N1 receive state machine.
    reg r1, r2;
    reg[1 : 0] rs;
    reg[8 : 0] rc;
    reg[2 : 0] rb;
    reg[7 : 0] rd;
    reg rv;
    always @ (posedge clk or negedge rst_n) begin
        if (! rst_n) begin
            r1 <= 1;
            r2 <= 1;
            rs <= 0;
            rc <= 0;
            rb <= 0;
            rd <= 0;
            rv <= 0;
        end else begin
            r1 <= uart_rx;
            r2 <= r1;
            rv <= 0;
            case (rs)
                0 : begin
                    rc <= 0;
                    rb <= 0;
                    if (! r2) rs <= 1;
                end
                1 : if (rc == N / 2 - 1) begin
                    rc <= 0;
                    rs <= r2 ? 0 : 2;
                end else rc <= rc + 1'b1;
                2 : if (rc == N - 1) begin
                    rc <= 0;
                    rd[rb] <= r2;
                    if (rb == 7) rs <= 3;
                    else rb <= rb + 1'b1;
                end else rc <= rc + 1'b1;
                3 : if (rc == N - 1) begin
                    rc <= 0;
                    rv <= r2;
                    rs <= 0;
                end else rc <= rc + 1'b1;
            endcase
        end
    end

    // 8N1 transmitter: start bit, eight data bits (LSB first), stop bit.
    reg[7 : 0] tx_data;
    reg tx_start, tx_busy;
    reg[9 : 0] tx_shift;
    reg[8 : 0] tc;
    reg[3 : 0] tb;
    assign uart_tx = tx_shift[0];
    always @ (posedge clk or negedge rst_n) begin
        if (! rst_n) begin
            tx_shift <= 10'h3ff;
            tc <= 0;
            tb <= 0;
            tx_busy <= 0;
        end else if (! tx_busy) begin
            if (tx_start) begin
                tx_shift <= {1'b1, tx_data, 1'b0};
                tc <= 0;
                tb <= 0;
                tx_busy <= 1;
            end
        end else if (tc == N - 1) begin
            tc <= 0;
            tx_shift <= {1'b1, tx_shift[9 : 1]};
            if (tb == 9) tx_busy <= 0;
            else tb <= tb + 1'b1;
        end else tc <= tc + 1'b1;
    end

    // Host protocol: B0 + 61470 weight bytes -> B1; A5 + 1024 image bytes -> 5A, class, 32-bit big-endian cycle count.
    reg[3 : 0] state;
    reg[9 : 0] index;
    reg[14 : 0] upload_addr;
    reg[15 : 0] upload_data;
    reg[2 : 0] tx_index;
    reg start, loaded, upload_reply;
    wire busy, done, ready, ram_done, initialized, nreq;
    wire[3 : 0] prediction;
    wire[23 : 0] naddr;
    wire[15 : 0] rdata;
    reg[31 : 0] cycles;
    reg[3 : 0] result;
    wire image_we =(state == 1) && rv;
    wire uploading =(state == 9 || state == 10);
    wire ureq =(state == 9);

    // SDRAM arbitration: host writes packed weight words; NPU reads them during inference.
    sdram_ctrl ram(.clk(clk),.rst(~ rst_n),.req(ureq | nreq),.wr(uploading),.addr(uploading ? {9'b0, upload_addr} : naddr),.wdata(upload_data),.rdata(rdata),.ready(ready),.done(ram_done),.initialized(initialized),.s_clk(s_clk),.s_cke(s_cke),.s_ncs(s_ncs),.s_nras(s_nras),.s_ncas(s_ncas),.s_nwe(s_nwe),.s_a(s_a),.s_ba(s_ba),.s_dqm(s_dqm),.s_db(s_db));

    // Inference engine and image write interface.
    lenet_top #(.BIASES_FILE(BIASES_FILE),.SHIFTS_FILE(SHIFTS_FILE)) npu(.clk(clk),.rst(~ rst_n),.start(start),.image_we(image_we),.image_addr(index),.image_data(rd),.busy(busy),.done(done),.prediction(prediction),.mem_req(nreq),.mem_addr(naddr),.mem_ready(ready),.mem_done(ram_done),.mem_data(rdata));
    always @ (posedge clk or negedge rst_n) begin
        if (! rst_n) begin
            state <= 0;
            index <= 0;
            tx_index <= 0;
            start <= 0;
            cycles <= 0;
            result <= 0;
            tx_start <= 0;
            tx_data <= 0;
            loaded <= 0;
            upload_addr <= 0;
            upload_data <= 0;
            upload_reply <= 0;
        end else begin
            start <= 0;
            tx_start <= 0;
            case (state)
                0 : if (rv) begin
                    if (rd == 8'hb0) begin
                        loaded <= 0;
                        upload_addr <= 0;
                        state <= 7;
                    end else if (rd == 8'ha5 && loaded) begin
                        index <= 0;
                        upload_reply <= 0;
                        state <= 1;
                    end
                end
                1 : if (rv) begin
                    if (index == 1023) state <= 2;
                    else index <= index + 1'b1;
                end
                2 : begin
                    start <= 1;
                    cycles <= 0;
                    state <= 3;
                end
                3 : begin
                    if (busy) cycles <= cycles + 1'b1;
                    if (done) begin
                        result <= prediction;
                        tx_index <= 0;
                        state <= 4;
                    end
                end
                4 : if (! tx_busy) begin
                    if (upload_reply) tx_data <= 8'hb1;
                    else case (tx_index) 0 : tx_data <= 8'h5a;
                    1 : tx_data <= {4'b0, result};
                    2 : tx_data <= cycles[31 : 24];
                    3 : tx_data <= cycles[23 : 16];
                    4 : tx_data <= cycles[15 : 8];
                    5 : tx_data <= cycles[7 : 0];
                    default : tx_data <= 0;
                endcase
                tx_start <= 1;
                state <= 5;
            end
            5 : if (tx_busy) state <= 6;
            6 : if (! tx_busy) begin
                if (upload_reply || tx_index == 5) state <= 0;
                else begin
                    tx_index <= tx_index + 1'b1;
                    state <= 4;
                end
            end
            7 : if (rv) begin
                upload_data[7 : 0] <= rd;
                state <= 8;
            end
            8 : if (rv) begin
                upload_data[15 : 8] <= rd;
                state <= 9;
            end
            9 : if (ready) state <= 10;
            10 : if (ram_done) begin
                if (upload_addr == 30734) begin
                    loaded <= 1;
                    upload_reply <= 1;
                    state <= 4;
                end else begin
                    upload_addr <= upload_addr + 1'b1;
                    state <= 7;
                end
            end
            default : state <= 0;
        endcase
    end
end
endmodule
