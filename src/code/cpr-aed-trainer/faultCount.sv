module faultCount(clk, reset, errors, counts, total, anyFault);
	input logic clk, reset;
	input logic [5:0] errors;
	output logic [5:0][4:0] counts;
	output logic [8:0] total;
	output logic anyFault;
	logic [5:0] incr; 
	
	
	integer i;
	always_comb begin
	
		for (i = 0; i < 6; i = i+1) 
			incr[i] = errors[i] & (counts[i] != 5'b10000); 
	end
	
	
	counter #(.WIDTH(5)) slow (.out(counts[0]), .incr(incr[0]), .reset, .clk);
	counter #(.WIDTH(5)) fast (.out(counts[1]), .incr(incr[1]), .reset, .clk);
	counter #(.WIDTH(5)) breathErr (.out(counts[2]), .incr(incr[2]), .reset, .clk);
	counter #(.WIDTH(5)) checkErr (.out(counts[3]), .incr(incr[3]), .reset, .clk);
	counter #(.WIDTH(5)) handsOffErr (.out(counts[4]), .incr(incr[4]), .reset, .clk);
	counter #(.WIDTH(5)) shockErr (.out(counts[5]), .incr(incr[5]), .reset, .clk);
	
	assign anyFault = errors[0] | errors[1] | errors[2] | errors[3] | errors[4] | errors[5];
	counter #(.WIDTH(9)) totalCount (.out(total), .incr(anyFault), .reset, .clk);
	
endmodule

module faultCount_testbench();
	 logic clk, reset;
	 logic [5:0] errors;
	 logic [5:0][4:0] counts;
	 logic [8:0] total;
	 logic anyFault;
	
	faultCount dut(.clk, .reset, .errors, .counts, .total, .anyFault);
	
	parameter period = 100;
	
	initial begin
		clk <= 0;
		forever #(period/2) clk <= ~clk;
	end
	
	initial begin
		errors <= 6'b000000; reset <= 1; @(posedge clk);
		reset <= 0; errors <= 6'b000001; @(posedge clk);
		errors <= 6'b000010; @(posedge clk);
		errors <= 6'b000100; @(posedge clk);
		errors <= 6'b001000; @(posedge clk);
		errors <= 6'b010000; @(posedge clk);
		errors <= 6'b100000; @(posedge clk);
		errors <= 6'b000000; @(posedge clk);
		errors <= 6'b000001; @(posedge clk);
		errors <= 6'b100000; @(posedge clk);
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
		errors <= 6'b000000; @(posedge clk);
		@(posedge clk);
		
		$stop;
	end
endmodule