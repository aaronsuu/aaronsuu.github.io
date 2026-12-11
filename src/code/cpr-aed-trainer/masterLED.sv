module masterLED(code, counts, red, green, blue);
	input logic [2:0] code;
	input logic [5:0][4:0] counts;
	output logic [15:0][15:0] red, green, blue;
	
	logic [15:0][15:0] boltPic, xPic, pulsePic, heartPic, breathPic, firstAidPic;
	logic [15:0][15:0] sbRed, sbGreen, sbBlue;
	
	//Scoreboard
	scoreboard chart (.counts(counts), .red(sbRed), .green(sbGreen), .blue(sbBlue));

	//Cross
	
	assign xPic[0]  = 16'b1111111111111111;
	assign xPic[1]  = 16'b1110000000000111;
	assign xPic[2]  = 16'b1011000000001101;
	assign xPic[3]  = 16'b1001100000011001;
	assign xPic[4]  = 16'b1000110000110001;
	assign xPic[5]  = 16'b1000011001100001;
	assign xPic[6]  = 16'b1000001111000001;
	assign xPic[7]  = 16'b1000000110000001;
	assign xPic[8]  = 16'b1000001111000001;
	assign xPic[9]  = 16'b1000011001100001;
	assign xPic[10] = 16'b1000110000110001;
	assign xPic[11] = 16'b1001100000011001;
	assign xPic[12] = 16'b1011000000001101;
	assign xPic[13] = 16'b1110000000000111;
	assign xPic[14] = 16'b1100000000000011;
	assign xPic[15] = 16'b1111111111111111;
	
	
	// Heart (CPR)
	assign heartPic[0]  = 16'b0000000000000000;
	assign heartPic[1]  = 16'b0000000000000000;
	assign heartPic[2]  = 16'b0000000000000000;
	assign heartPic[3]  = 16'b0000000000000000;
	assign heartPic[4]  = 16'b0000000000000000;
	assign heartPic[5]  = 16'b0000011001100000;
	assign heartPic[6]  = 16'b0000111111110000;
	assign heartPic[7]  = 16'b0000111111110000;
	assign heartPic[8]  = 16'b0000011111100000;
	assign heartPic[9]  = 16'b0000001111000000;
	assign heartPic[10] = 16'b0000000110000000;
	assign heartPic[11] = 16'b0000000000000000;
	assign heartPic[12] = 16'b0000000000000000;
	assign heartPic[13] = 16'b0000000000000000;
	assign heartPic[14] = 16'b0000000000000000;
	assign heartPic[15] = 16'b0000000000000000;
	
	//Bolt	
	assign boltPic[0]  = 16'b0000000011111100;
	assign boltPic[1]  = 16'b0000000111111000;
	assign boltPic[2]  = 16'b0000001111110000;
	assign boltPic[3]  = 16'b0000011111100000;
	assign boltPic[4]  = 16'b0000111111000000;
	assign boltPic[5]  = 16'b0001111110000000;
	assign boltPic[6]  = 16'b0011111111111100;
	assign boltPic[7]  = 16'b0111111111111000;
	assign boltPic[8]  = 16'b0000000111110000;
	assign boltPic[9]  = 16'b0000001111100000;
	assign boltPic[10] = 16'b0000011111000000;
	assign boltPic[11] = 16'b0000111110000000;
	assign boltPic[12] = 16'b0001111100000000;
	assign boltPic[13] = 16'b0001111000000000;
	assign boltPic[14] = 16'b0011100000000000;
	assign boltPic[15] = 16'b0011000000000000;
	
	// AED Ana
	assign pulsePic[0]  = 16'b0000000000000000;
	assign pulsePic[1]  = 16'b0000000000000000;
	assign pulsePic[2]  = 16'b0000000000000000;
	assign pulsePic[3]  = 16'b0000001100000000;
	assign pulsePic[4]  = 16'b0000001100000000;
	assign pulsePic[5]  = 16'b0000001100000000;
	assign pulsePic[6]  = 16'b0000001100000000;
	assign pulsePic[7]  = 16'b0000001100000000;
	assign pulsePic[8]  = 16'b0001001100011000;
	assign pulsePic[9]  = 16'b1110101111100111;
	assign pulsePic[10] = 16'b0000010110000000;
	assign pulsePic[11] = 16'b0000000110000000;
	assign pulsePic[12] = 16'b0000000110000000;
	assign pulsePic[13] = 16'b0000000000000000;
	assign pulsePic[14] = 16'b0000000000000000;
	assign pulsePic[15] = 16'b0000000000000000;
	
	//Breathing pic
	assign breathPic[0]  = 16'b0000000110000000;
	assign breathPic[1]  = 16'b0000000110000000;
	assign breathPic[2]  = 16'b0000000110000000;
	assign breathPic[3]  = 16'b0000000110000000;
	assign breathPic[4]  = 16'b0000000110000000;
	assign breathPic[5]  = 16'b0000001111000000;
	assign breathPic[6]  = 16'b0000011001100000;
	assign breathPic[7]  = 16'b0000111001110000;
	assign breathPic[8]  = 16'b0000111001110000;
	assign breathPic[9]  = 16'b0001111001110000;
	assign breathPic[10] = 16'b0001111001111000;
	assign breathPic[11] = 16'b0011111001111100;
	assign breathPic[12] = 16'b0000000000000000;
	assign breathPic[13] = 16'b0000000000000000;
	assign breathPic[14] = 16'b0000000000000000;
	assign breathPic[15] = 16'b0000000000000000;
	
	// firstAid Pic
	assign firstAidPic[0]  = 16'b0000000000000000;
	assign firstAidPic[1]  = 16'b0000000000000000;
	assign firstAidPic[2]  = 16'b0000000000000000;
	assign firstAidPic[3]  = 16'b0000000000000000;
	assign firstAidPic[4]  = 16'b0000000000000000;
	assign firstAidPic[5]  = 16'b0000001110000000;
	assign firstAidPic[6]  = 16'b0000001110000000;
	assign firstAidPic[7]  = 16'b0000111111100000;
	assign firstAidPic[8]  = 16'b0000111111100000;
	assign firstAidPic[9]  = 16'b0000001110000000;
	assign firstAidPic[10] = 16'b0000001110000000;
	assign firstAidPic[11] = 16'b0000000000000000;
	assign firstAidPic[12] = 16'b0000000000000000;
	assign firstAidPic[13] = 16'b0000000000000000;
	assign firstAidPic[14] = 16'b0000000000000000;
	assign firstAidPic[15] = 16'b0000000000000000;
	
	always_comb begin
		case(code) 
			3'b001: begin
				red   = boltPic;
				green = boltPic;
				blue = 0;
			end
			3'b010: begin
				red = boltPic | xPic;
				green = boltPic & ~xPic;
				blue = 0;
			end
			3'b011:begin
				red = 0;
				green = pulsePic;
				blue = 0;
			end
			3'b100: begin
				red = heartPic;
				green = 0;
				blue = 0;
			end
			3'b101: begin
				red = sbRed;
				green = sbGreen;
				blue = sbBlue;
			end
			3'b110: begin
				red = 0;
				green = 0;
				blue = breathPic;
			end
			
			3'b111: begin
				red = 0;
				green = firstAidPic;
				blue = 0;
			end
			
			
			
			
			default: begin
				red = 0;
				green = 0;
				blue = 0;
			end
		endcase
	end
endmodule


module masterLED_testbench();
	logic [2:0] code;
	logic [5:0][4:0] counts;
	logic [15:0][15:0] red, green, blue;

	masterLED dut (.code, .counts, .red, .green, .blue);

	initial begin
		counts[0] = 5'b00000;
		counts[1] = 5'b00011;
		counts[2] = 5'b00001;
		counts[3] = 5'b00000;
		counts[4] = 5'b01111;
		counts[5] = 5'b10000;

		code = 3'b000; #10;
		code = 3'b001; #10;
		code = 3'b010; #10;
		code = 3'b011; #10;
		code = 3'b100; #10;
		code = 3'b101; #10;
		code = 3'b110; #10;
		code = 3'b111; #10;
		$stop;
	end
endmodule