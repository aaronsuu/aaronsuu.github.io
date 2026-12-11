module timer #(parameter WIDTH = 29, CYCLES = 500000000) (done, clear, reset, clk);
	output logic done;
	input logic clear, clk, reset;
	
	logic [WIDTH-1:0] count;
	logic masterReset;
	logic timesUp;
	
	assign masterReset = reset | clear | done;
	
	counter #(.WIDTH(WIDTH)) ticks(.out(count), .incr(1'b1), .reset(masterReset), .clk);
	
	assign done = (count == CYCLES - 1);
endmodule

module timer_testbench();
	logic done, clear, reset, clk;
	
	timer #(.WIDTH(3), .CYCLES(4)) dut(.done, .clear, .reset, .clk);
	
	parameter period = 100;
	
	initial begin
		clk <= 1;
		forever #(period/2) clk <= ~clk;
	end
	
	integer i;
	
	initial begin
		clear <= 0; reset <= 1; @(posedge clk);
		reset <= 0; 				@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
		clear <= 1;								@(posedge clk);
		clear <= 0;								@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
		$stop;
	end
endmodule