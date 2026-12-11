module breathCount (clk, reset, KEY, active, cprActive, done, fault);
	input logic clk, reset, KEY, active, cprActive;
	output logic fault, done;
	
	logic pulse, countReset;
	logic[1:0] count;
	
	
	userIn breathBtn (.out(pulse), .reset, .in(~KEY), .clk);
	
	assign countReset = reset | ~active;
	counter #(.WIDTH(2)) breathCounter (.out(count), .incr(pulse & active), .reset(countReset), .clk);
	
	assign done  = pulse & active & (count == 2'b01);
	assign fault = pulse & cprActive;
	
	
endmodule



module breathCount_testbench();
	logic clk, reset, KEY, active, cprActive;
	logic done, fault;

	breathCount dut (.clk, .reset, .KEY, .active, .cprActive, .done, .fault);

	parameter period = 100;

	initial begin
		clk <= 0;
		forever #(period/2) clk <= ~clk;
	end

	initial begin
		KEY <= 1; active <= 0; cprActive <= 0; reset <= 1;	@(posedge clk);
		reset <= 0;											@(posedge clk);
		cprActive <= 1;										@(posedge clk);
		KEY <= 0;											@(posedge clk);
															@(posedge clk);
															@(posedge clk);
		KEY <= 1;											@(posedge clk);
															@(posedge clk);
		cprActive <= 0;										@(posedge clk);
		active <= 1;										@(posedge clk);
		KEY <= 0;											@(posedge clk);
															@(posedge clk);
															@(posedge clk);
		KEY <= 1;											@(posedge clk);
															@(posedge clk);
		KEY <= 0;											@(posedge clk);
															@(posedge clk);
															@(posedge clk);
		KEY <= 1;											@(posedge clk);
															@(posedge clk);
		active <= 0;										@(posedge clk);
															@(posedge clk);
		active <= 1;										@(posedge clk);
		KEY <= 0;											@(posedge clk);
															@(posedge clk);
															@(posedge clk);
		KEY <= 1;											@(posedge clk);
															@(posedge clk);
															@(posedge clk);
		$stop;
	end
endmodule