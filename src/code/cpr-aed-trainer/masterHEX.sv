module masterHEX(status, value, showValue, HEX0, HEX1, HEX2, HEX3, HEX4, HEX5);
	input logic [3:0] status;
	input logic [8:0] value;
	input logic showValue;
	output logic [6:0] HEX0, HEX1, HEX2, HEX3, HEX4, HEX5;

	logic [4:0] count;
	logic [3:0] ones;
	logic [3:0] tens;
	logic [3:0] hundred;
	
	logic [6:0] onesLeds, tensLeds, hundredLeds;
	
	assign hundred = value / 100;
	assign tens = (value / 10) % 10;
	assign ones = value % 10;
	
	seg7 hundredDisplay (.bcd(hundred), .leds(hundredLeds));
	seg7 tensDisplay (.bcd(tens), .leds(tensLeds));
	seg7 onesDisplay (.bcd(ones), .leds(onesLeds));
	
	
	always_comb begin
		case (status)
			4'b0001: begin //ready
				HEX5 = 7'b0101111;
				HEX4 = 7'b0100001;
				HEX3 = 7'b0010001;
			end				
			4'b0010: begin
				HEX5 = 7'b1000110; //C
				HEX4 = 7'b0001011; //h
				HEX3 = 7'b0100111; //c
			end	
			
			4'b0011: begin 
				HEX5 = 7'b1000110; //c
				HEX4 = 7'b0001100; //p
				HEX3 = 7'b0101111; //r
			end
			
			4'b0100: begin 
				HEX5 = 7'b0000011; //b
				HEX4 = 7'b0101111; //r
				HEX3 = 7'b1111111; //
			end

			4'b0101: begin
				HEX5 = 7'b0001000; //A
				HEX4 = 7'b0101011; //n
				HEX3 = 7'b0001000; //A

			end
			
			4'b0110: begin 
				HEX5 = 7'b0010010; //S
				HEX4 = 7'b0001011; //h
				HEX3 = 7'b1000110; //C
			end
			
			4'b0111: begin
				HEX5 = 7'b0101011; //n
				HEX4 = 7'b0010010; //S
				HEX3 = 7'b0001011; //h
			end
			
			4'b1000: begin
				HEX5 = 7'b0000110; //E
				HEX4 = 7'b0101011; //n
				HEX3 = 7'b0100001; //d
			end
			
			4'b1001: begin
				HEX5 = 7'b0000110; //E
				HEX4 = 7'b0101111; //r
				HEX3 = 7'b0101111; //r
			end
			
			default: begin
				HEX5 = 7'b1111111;
				HEX4 = 7'b1111111;
				HEX3 = 7'b1111111;
			end			
		endcase
	end
		
		
		always_comb begin
			if (showValue) begin
				HEX2 = hundredLeds;
				HEX1 = tensLeds;
				HEX0 = onesLeds;
			end else begin
				HEX2 = 7'b1111111;
				HEX1 = 7'b1111111;
				HEX0 = 7'b1111111;
			end
		end
endmodule



module masterHEX_testbench();
	logic [3:0] status;
	logic [8:0] value;
	logic showValue;
	logic [6:0] HEX0, HEX1, HEX2, HEX3, HEX4, HEX5;

	masterHEX dut (.status, .value, .showValue, .HEX0, .HEX1, .HEX2, .HEX3, .HEX4, .HEX5);

	initial begin
	
		value = 9'b001110001; showValue = 1'b1;
		status = 4'b0000; #10;
		status = 4'b0001; #10;
		status = 4'b0010; #10;
		status = 4'b0011; #10;
		status = 4'b0100; #10;
		status = 4'b0101; #10;
		status = 4'b0110; #10;
		status = 4'b0111; #10;
		status = 4'b1000; 
		value = 9'b000000111; #10;
		status = 4'b1001; #10;
		status = 4'b1111; #10;
		showValue = 1'b0; #10;
		$stop;
		
	end
	
	
	
	
endmodule
