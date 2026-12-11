module counter #(parameter WIDTH=8) (out, incr, reset, clk);
	output logic[WIDTH-1:0] out;
	input logic incr, reset, clk;
	
	always_ff @(posedge clk) begin
		if(reset)
			out <= 0;
		else if (incr)
			out <= out + 1;
		else
			out <= out;
	end
endmodule


module counter_testbench();
	logic[2:0] out;
	logic incr, reset, clk;
	
	counter #(.WIDTH(3)) dut(.out, .incr, .reset, .clk);
	
	parameter period = 100;
	
	initial begin
		clk <= 1;
		forever #(period/2) clk <= ~clk;
	end
	
	integer i;
	
	initial begin
		incr <= 0; reset <= 1; @(posedge clk);
		reset <= 0;					@(posedge clk);
										@(posedge clk);
										
		incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
				incr <= 1;					@(posedge clk);
		incr <= 0;					@(posedge clk);
		incr <= 1;					@(posedge clk);
		reset <= 1; @(posedge clk);
		reset <= 0;					@(posedge clk);
		incr <= 0;					@(posedge clk);
		
		$stop;
	end
endmodule

		