module lsfr(clk, reset, out);
	input logic clk, reset;
	output logic [3:0] out;
	
	logic feedback;
	
	
	xnor gate(feedback, out[3], out[2]); 
	
	always_ff@(posedge clk) begin
		if(reset)
			out <= 4'b0000;
		else begin
			out[0] <= feedback;
			out[1] <= out[0];
			out[2] <= out[1];
			out[3] <= out[2];

		end
	end
	
	
	
endmodule


module lsfr_testbench();
	logic clk, reset;
	logic [3:0] out;
	
	lsfr dut(.clk, .reset, .out);
	
	parameter clk_PERIOD = 50;
	initial begin
		clk <= 0;
		forever #(clk_PERIOD/2) clk <= ~clk;
	end
	

    	initial begin
			reset <= 1; 			@(posedge clk); // Always reset FSMs at start
			reset <= 0;          @(posedge clk);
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
			reset <= 0;				@(posedge clk);
			reset <= 0;          @(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
			$stop; // End the simulation.
	end
endmodule