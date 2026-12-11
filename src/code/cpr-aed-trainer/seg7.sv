module seg7 (bcd, leds);
	input logic [3:0] bcd;
	output logic [6:0] leds;
	logic [6:0] segs;
	always_comb begin
		case (bcd)
		// Light: 6543210
		4'b0000: segs = 7'b0111111; // 0
		4'b0001: segs = 7'b0000110; // 1
		4'b0010: segs = 7'b1011011; // 2
		4'b0011: segs = 7'b1001111; // 3
		4'b0100: segs = 7'b1100110; // 4
		4'b0101: segs = 7'b1101101; // 5
		4'b0110: segs = 7'b1111101; // 6
		4'b0111: segs = 7'b0000111; // 7
		4'b1000: segs = 7'b1111111; // 8
		4'b1001: segs = 7'b1101111; // 9
		default: segs = 7'bX;
		endcase
	end
	
	assign leds = ~segs;
endmodule

module seg7_testbench();
  logic [3:0] bcd;
  logic [6:0] leds;
  integer i;
 
  seg7 dut(.bcd, .leds);
 
  initial begin
    for (i = 0; i < 16; i++) begin
      bcd = i; #10;
    end
    $stop;
  end
endmodule