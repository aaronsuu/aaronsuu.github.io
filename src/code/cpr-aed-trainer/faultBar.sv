module faultBar (count, red, green);
	input logic [4:0]  count;
	output logic [15:0] red, green;
	
	always_comb begin
		green = 16'b0000000000000000;
		
		
		case (count)
			5'b00000: begin
				red   = 16'b0000000000000000;
				green = 16'b1000000000000000;
				
				
			end		
			
			
			
			
			
			
			5'b00001: red = 16'b1000000000000000;
			5'b00010: red = 16'b1100000000000000;
			5'b00011: red = 16'b1110000000000000;
			5'b00100: red = 16'b1111000000000000;
			5'b00101: red = 16'b1111100000000000;
			5'b00110: red = 16'b1111110000000000;
			5'b00111: red = 16'b1111111000000000;
			5'b01000: red = 16'b1111111100000000;
			5'b01001: red = 16'b1111111110000000;
			5'b01010: red = 16'b1111111111000000;
			5'b01011: red = 16'b1111111111100000;
			5'b01100: red = 16'b1111111111110000;
			5'b01101: red = 16'b1111111111111000;
			5'b01110: red = 16'b1111111111111100;
			5'b01111: red = 16'b1111111111111110;
			default:  red = 16'b1111111111111111;
		endcase
		
		
		
	end
endmodule	



module faultBar_testbench();
	logic [4:0]  count;
	logic [15:0] red, green;

	faultBar dut (.count, .red, .green);

	initial begin
		count = 5'b00000;	#10;
		count = 5'b00001;	#10;
		count = 5'b00011;	#10;
		count = 5'b01000;	#10;
		count = 5'b01111;	#10;
		count = 5'b10000;	#10;
		count = 5'b10100;	#10;
		$stop;
		
		
	end
endmodule