module bpmCount #(parameter WINDOW=300000000) (bpm, pulse, reset, clk, inWindow);
    input logic pulse, reset, clk;
	 output logic inWindow;
    output logic [8:0] bpm;

    logic [28:0] timer;
    logic [5:0] count;
    logic windowend;
    logic moduleReset;

    assign windowend = (timer == WINDOW - 1);
    assign moduleReset = reset | windowend;

    counter #(.WIDTH(29)) sixSec(.out(timer), .incr(1'b1), .reset(moduleReset), .clk);

    counter #(.WIDTH(6)) pressInWindow(.out(count), .incr(pulse), .reset(moduleReset), .clk);

    always_ff @(posedge clk) begin
        if(reset)
            bpm <= 0;
        else if (windowend)
            bpm <= count * 10;
        else
            bpm <= bpm; //BEcause no presses, = bpm is dead

    end
endmodule

module bpmCount_testbench();
	logic [8:0] bpm;
	logic pulse, reset, clk;


	bpmCount #(.WINDOW(10)) dut (.bpm, .pulse, .reset, .clk);

	parameter period = 100;

	initial begin
		clk <= 0;
		forever #(period/2) clk <= ~clk;
	end


	initial begin
		pulse <= 0; reset <= 1;		@(posedge clk); // Always reset at start
		reset <= 0; pulse <= 1;		@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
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
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		reset <= 1;					@(posedge clk);
		reset <= 0; pulse <= 1;		@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
		pulse <= 1;					@(posedge clk);
		pulse <= 0;					@(posedge clk);
									@(posedge clk);
									@(posedge clk);
									@(posedge clk);

		$stop;
	end
endmodule