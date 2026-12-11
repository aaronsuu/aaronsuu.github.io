module scoreboard(counts, red, green, blue);
	input  logic [5:0][4:0]   counts;
	output logic [15:0][15:0] red, green, blue;
	
	genvar i;
	
	assign blue = 0; //nothing regardless
	
	generate
		for (i = 0; i < 16; i++) begin  : rows
			if ((i % 2 == 0) && (i < 12))begin: barRow
				faultBar bar (.count(counts[i/2]), .red(red[i]), .green(green[i]));
			end
			else begin : offRow
				assign red[i]   = 16'b0000000000000000;
				assign green[i]   = 16'b0000000000000000;
			end
		end
	endgenerate 

endmodule

module scoreboard_testbench();
	logic [5:0][4:0]   counts;
	logic [15:0][15:0] red, green, blue;

	scoreboard dut (.counts, .red, .green, .blue);

	initial begin
		counts[0] = 5'b00000; 
		counts[1] = 5'b00000; 
		counts[2] = 5'b00000; 
		counts[3] = 5'b00000; 
		counts[4] = 5'b00000; 
		counts[5] = 5'b00000; #10;
		counts[0] = 5'b00011; 
		counts[1] = 5'b00001; 
		counts[2] = 5'b00000; 
		counts[3] = 5'b10000; 
		counts[4] = 5'b00111; 
		counts[5] = 5'b00010; #10;
		counts[0] = 5'b10100; 
		counts[1] = 5'b01111; 
		counts[2] = 5'b00001; 
		counts[3] = 5'b00000; 
		counts[4] = 5'b00000; 
		counts[5] = 5'b00000; #10;
		$stop;
	end
endmodule