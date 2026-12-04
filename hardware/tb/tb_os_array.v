`timescale 1ns/1ps
// Self-checking matrix multiplication test; override N with Icarus -P.
module tb_os_array;
    parameter N = 4;
    localparam K = 9;
    reg clk = 0;
    always #10 clk = ~clk;
    reg rst, clear, en;
    reg [N*8-1:0] ain, win;
    reg [N-1:0] av, wv;
    wire [N*N*16-1:0] accum;
    reg signed [7:0] a [0:N*K-1];
    reg signed [7:0] b [0:K*N-1];
    reg signed [15:0] expected;
    reg [N*N*16-1:0] snapshot;
    integer r,c,k,t,trial,errors;
    os_array_raw #(.ROWS(N), .COLS(N)) dut(
        .clk(clk), .rst(rst), .clear(clear), .en(en),
        .ain(ain), .win(win), .av(av), .wv(wv), .accum(accum)
    );
    initial begin
        rst=1; clear=0; en=0; ain=0; win=0; av=0; wv=0; errors=0;
        repeat (2) @(negedge clk);
        rst=0;
        for (trial=0; trial<3; trial=trial+1) begin
            clear=1; en=0;
            @(negedge clk);
            if (accum !== 0) errors=errors+1;
            clear=0; en=1;
            // Mixed signs, positive overflow, negative overflow.
            for (r=0;r<N;r=r+1)
                for(k=0;k<K;k=k+1)
                    a[r*K+k] = trial==0 ? (r*13-k*7+3) : -128;
            for(k=0;k<K;k=k+1)
                for(c=0;c<N;c=c+1)
                    b[k*N+c] = trial==0 ? (k*11-c*17-5) : (trial==1 ? -128 : 127);
            // Skew each boundary lane and drain the longest PE path.
            for(t=0;t<K+2*(N-1);t=t+1) begin
                ain=0; win=0; av=0; wv=0;
                for(r=0;r<N;r=r+1) begin
                    k=t-r;
                    if(k>=0 && k<K) begin ain[r*8+:8]=a[r*K+k]; av[r]=1; end
                end
                for(c=0;c<N;c=c+1) begin
                    k=t-c;
                    if(k>=0 && k<K) begin win[c*8+:8]=b[k*N+c]; wv[c]=1; end
                end
                if(t==2) begin
                    snapshot=accum; en=0;
                    @(negedge clk);
                    if(accum !== snapshot) errors=errors+1;
                    en=1;
                end
                @(negedge clk);
            end
            for(r=0;r<N;r=r+1) begin
                for(c=0;c<N;c=c+1) begin
                    expected=0;
                    for(k=0;k<K;k=k+1) expected=expected+a[r*K+k]*b[k*N+c];
                    if(accum[(r*N+c)*16+:16] !== expected) begin
                        $display("FAIL trial=%0d PE(%0d,%0d) got=%h expected=%h",trial,r,c,accum[(r*N+c)*16+:16],expected);
                        errors=errors+1;
                    end
                end
            end
        end
        if(errors==0) $display("PASS: %0dx%0d, 3 matrix tests",N,N);
        else $display("FAIL: %0d errors",errors);
        $finish;
    end
endmodule
