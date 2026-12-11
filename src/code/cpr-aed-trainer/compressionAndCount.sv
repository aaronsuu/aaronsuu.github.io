module compressionAndCount #(parameter WINDOW=300000000)(clk, reset, KEY, bpm, cycle);
	output logic cycle;
	input logic KEY;
	input logic reset;
	input logic clk;
	logic normalResetAndCycleMax;
	output logic [8:0] bpm;
	logic pulse;
	
	
	logic [4:0] count;
	
	userIn but(.out(pulse), .reset, .in(~KEY), .clk);
	assign cycle = (count == 5'b11110);
	assign normalResetAndCycleMax = reset | cycle;
	counter #(.WIDTH(5)) compCounter(.out(count), .incr(pulse), .reset(normalResetAndCycleMax), .clk);
	
	bpmCount#(.WINDOW(WINDOW)) countRate(.bpm, .pulse, .reset, .clk);
	

	
endmodule



module compressionAndCount_testbench();
	logic [8:0] bpm;
	logic cycle, KEY, reset, clk;

	compressionAndCount #(.WINDOW(20)) dut (.clk, .reset, .KEY, .bpm, .cycle);

	parameter period = 100;

	initial begin
		clk <= 0;
		forever #(period/2) clk <= ~clk;
	end

	initial begin
		KEY <= 1; reset <= 1;	@(posedge clk);
		reset <= 0;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		reset <= 1;				@(posedge clk);
		reset <= 0;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
		KEY <= 0;				@(posedge clk);
		KEY <= 1;				@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);
								@(posedge clk);

		$stop;
	end
endmodule