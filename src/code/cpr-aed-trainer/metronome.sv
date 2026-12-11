module metronome #(parameter BEAT=27272727, FLASH = 5000000) (clk, reset, flash);
	input logic clk, reset;
	output logic flash;
	
	logic beat, done;
	
	timer #(.WIDTH(29), .CYCLES(BEAT)) beatTime (.done(beat), .clear(1'b0), .reset, .clk);
	timer #(.WIDTH(29), .CYCLES(FLASH)) flashTime (.done(done), .clear(beat), .reset, .clk);
	
	always_ff @(posedge clk) begin
		if (reset)
			flash <= 1'b0;
		else if (beat)
			flash <= 1'b1;
		else if (done)
			flash <= 1'b0;
		else
			flash <= flash;
	end

endmodule

module metronome_testbench();
	logic clk, reset, flash;
	
	metronome #(.BEAT(10), .FLASH(3)) dut(.clk, .reset, .flash);
	
	parameter period = 100;
	
	initial begin
		clk <= 0;
		forever #(period/2) clk <= ~clk;
	end
	
	initial begin
		reset<=1;		@(posedge clk);
		reset <= 0;		@(posedge clk);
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