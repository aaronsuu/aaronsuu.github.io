module userIn (out, reset, in, clk);
	input logic clk, in, reset;
	output logic out;

    logic dff1, dff2;

    always_ff @(posedge clk) begin
        dff1 <= in;
        dff2 <= dff1;
    end

    enum logic[1:0] {idle, press, holding} ps,ns;

    always_comb begin
        case(ps)
            idle: if(dff2) ns = press;
                else ns = idle;
            press: if(dff2) ns = holding;
                else ns = idle;
            holding: if(dff2) ns = holding;
                else ns = idle;

            default: ns = idle;
        endcase
    end

    assign out = (ps == press);

    always_ff @(posedge clk) begin
        if(reset) ps <= idle;
        else ps <= ns;
    end

endmodule

module userInput_testbench();
    logic out, reset, in, clk;

    userIn dut (out, reset, in, clk);

    parameter clk_PERIOD = 100;

    initial begin
        clk <= 0;
        forever #(clk_PERIOD/2) clk <= ~clk;
    end

    	initial begin
										@(posedge clk);
			reset <= 1; in <=0; 		@(posedge clk); // Always reset FSMs at start
			reset <= 0;             	@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
			in <= 1;    			    @(posedge clk);
			             				@(posedge clk);
			            				@(posedge clk);
										@(posedge clk);
										@(posedge clk);
			in <= 0;					@(posedge clk);
                                        @(posedge clk);
			            				@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
                                        @(posedge clk);
			in <= 1;            	    @(posedge clk);
			in <= 0;					@(posedge clk);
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
			in <= 1;					@(posedge clk);
			in <= 0;				    @(posedge clk);
			in <= 1;					@(posedge clk);
            in <= 0;                 @(posedge clk);
                                        @(posedge clk);
			            				@(posedge clk);
										@(posedge clk);
										@(posedge clk);
										@(posedge clk);
            in <= 1;                 @(posedge clk);
                                        @(posedge clk);
			reset <= 1;            	    @(posedge clk);
			reset <= 0;					@(posedge clk);
										@(posedge clk);
			in <= 0;					@(posedge clk);
                                        @(posedge clk);

			$stop; // End the simulation.
	end



endmodule