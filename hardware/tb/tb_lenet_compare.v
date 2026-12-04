`timescale 1ns/1ps
module tb_lenet_compare;
 parameter N=10;
 reg clk=0,rst=1,start=0,image_we=0;
 reg [9:0] image_addr=0;
 reg [7:0] image_data=0;
 wire [1:0] busy,done,req;
 wire [3:0] pred0,pred1;
 wire [23:0] addr0,addr1;
 reg [1:0] response=0;
 reg [15:0] data0,data1;
 reg [7:0] weights[0:61469], images[0:N*1024-1], labels[0:N-1];
 reg [7:0] trace0[0:40959],trace1[0:40959];
 integer i,j,k,cycles0,cycles1,correct=0,errors=0;
 reg [1:0] finished=0;
 lenet_top_ref #(.BIASES_FILE("software/data/biases.mem"),.SHIFTS_FILE("software/data/shifts.mem")) ref_dut(clk,rst,start,image_we,image_addr,image_data,busy[0],done[0],pred0,req[0],addr0,1'b1,response[0],data0);
 lenet_top #(.BIASES_FILE("software/data/biases.mem"),.SHIFTS_FILE("software/data/shifts.mem")) dut(clk,rst,start,image_we,image_addr,image_data,busy[1],done[1],pred1,req[1],addr1,1'b1,response[1],data1);
 always #5 clk=~clk;
 // Functional SDRAM model: one response cycle, not physical SDRAM timing.
 always @(posedge clk) begin
   response <= req;
   if(req[0]) begin
     if(addr0>=30735) begin $display("FAIL reference weight address"); $finish; end
     data0 <= {weights[2*addr0+1],weights[2*addr0]};
   end
   if(req[1]) begin
     if(addr1>=30735) begin $display("FAIL 4x4 weight address"); $finish; end
     data1 <= {weights[2*addr1+1],weights[2*addr1]};
   end
   if(rst || start) begin cycles0<=0;cycles1<=0;finished<=0;end
   else begin
     if(busy[0]) cycles0<=cycles0+1;
     if(busy[1]) cycles1<=cycles1+1;
     finished<=finished|done;
   end
   if(!rst && (ref_dut.we0 || ref_dut.we1) && (ref_dut.state==4 || ref_dut.state==10))
     trace0[ref_dut.layer*8192+(ref_dut.state==10?  5000:0)+ref_dut.wraddr]<=ref_dut.wrdata;
   if(!rst && (dut.we0 || dut.we1) && (dut.state==4 || dut.state==10))
     trace1[dut.layer*8192+(dut.state==10?5000:0)+dut.wraddr]<=dut.wrdata;
 end
 task compare_range;
 input integer offset,count;
 integer n;
 begin
   for(n=offset;n<offset+count;n=n+1) begin
     if((^trace0[n] === 1'bx) || trace0[n] !== trace1[n]) begin
       if(errors<10) $display("Mismatch image=%0d trace=%0d ref=%h new=%h",i,n,trace0[n],trace1[n]);
       errors=errors+1;
     end
   end
 end
 endtask
 initial begin
   $readmemh("software/data/weights.mem",weights);
   $readmemh("software/data/images.hex",images,0,N*1024-1);
   $readmemh("software/data/labels.hex",labels,0,N-1);
   repeat(3) @(negedge clk); rst=0;
   for(i=0;i<N;i=i+1) begin
     for(k=0;k<40960;k=k+1) begin trace0[k]=8'hxx;trace1[k]=8'hxx;end
     for(j=0;j<1024;j=j+1) begin
       @(negedge clk); image_we=1;image_addr=j;image_data=images[i*1024+j];
     end
     @(negedge clk);image_we=0;start=1;
     @(negedge clk);start=0;
     wait(finished==2'b11); @(negedge clk);
     compare_range(0,4704);compare_range(5000,1176);
     compare_range(8192,1600);compare_range(8192+5000,400);
     compare_range(16384,120);compare_range(24576,84);compare_range(32768,10);
     if(pred0 !== pred1) errors=errors+1;
     if(pred1==labels[i]) correct=correct+1;
     $display("Image %0d label=%0d ref=%0d new=%0d cycles2=%0d cycles4=%0d errors=%0d",i,labels[i],pred0,pred1,cycles0,cycles1,errors);
     if(errors!=0) begin $display("FAIL");$finish;end
   end
   $display("PASS: %0d images, bit-exact layer outputs, accuracy=%0d/%0d",N,correct,N);$finish;
 end
 initial begin #(20000000.0*N); $display("FAIL: timeout");$finish;end
endmodule
