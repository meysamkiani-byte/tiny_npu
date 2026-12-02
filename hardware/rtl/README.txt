TinyNPU Studio — RTL build and host interface

ISE 14.7: XC6SLX9 FTG256 -2; top uart_lenet_top.
Add the four Verilog files and ax309.ucf. Bias and shift ROM paths
are relative to hardware/ise by default. No weight ROM is needed.
Reset the board before each new test.

Host: pip install pyserial; run software/python/TinyNPU_Studio.py.
Select software/data, the serial port and the image count.
The GUI uses weights.mem (unpacked bytes), images.hex and labels.hex.
UART: 115200 baud, 8N1. B0 + 61470 bytes -> B1.
A5 + 1024 bytes -> 5A + class + 4-byte big-endian cycle count.
B1 acknowledges upload completion; it is not readback verification.

Cleanup validation: RTL lexical tokens and Python ASTs preserved.
ISE synthesis, RTL simulation and physical board testing not repeated.
