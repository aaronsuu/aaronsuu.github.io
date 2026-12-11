module analyze #(parameter ANALYZE=500000000, NOSHOCK = 500000000, SHOCKLATE = 500000000) (clk, reset, start, finalStatus, errorCode, KEY, showBolt, rosc);
	input	 logic [3:0] KEY;
	input	 logic clk, reset, start;
	output logic finalStatus;
	output logic [1:0] errorCode;
	output logic [1:0] showBolt;
	output logic rosc;
	
	//Module Vars
	logic [3:0] random;
	logic shockAdv;
	logic shockLate, lateCounted;
	logic cpr;
	logic shockPulse;
	logic timerClear, tenSeconds, noShockDone;
	logic firstDone;
	
	
	//Define the states
	enum logic [1:0] {idle, analyzing, shock, noShock} ps, ns;
	
	
	lsfr rng(.clk, .reset, .out(random));
	userIn shockBtn(.out(shockPulse), .reset, .in(~KEY[0]), .clk);
	userIn cprBtn(.out(cpr), .reset, .in(~KEY[2]), .clk);
	
	//Timer
	assign timerClear = (ps != ns);
	timer #(.WIDTH(29), .CYCLES(ANALYZE)) analyzeTimer(.done(tenSeconds), .clear(timerClear), .reset, .clk);
	timer #(.WIDTH(29), .CYCLES(NOSHOCK)) noShockTimer(.done(noShockDone), .clear(timerClear), .reset, .clk);
	timer #(.WIDTH(29), .CYCLES(SHOCKLATE)) shockTimer(.done(shockLate), .clear(timerClear), .reset, .clk);
	
	
	
	//State Machine
	always_comb begin
		case(ps)
			idle: if (start) ns = analyzing;
				else ns = idle;
			analyzing: if (tenSeconds) begin
				if (shockAdv) ns = shock;
					else ns = noShock;
				end
				else ns = analyzing;
			shock: if (shockPulse) ns = idle;
					else ns = shock;
			noShock: if (noShockDone) ns = idle;
					else ns = noShock;
			default: ns = idle;
		endcase
	end
	
	
	//TO check if rng says shock advised
	always_ff@(posedge clk) begin
		if(reset)
			shockAdv <= 0;
		else if (start)
			shockAdv <= (random[1:0] == 2'b00);
		else
			shockAdv <= shockAdv;
	end
	
	//Switches ps
	always_ff@(posedge clk) begin
		if (reset) 
			ps <= idle;
		else
			ps<= ns;
	end
	
	assign finalStatus = (ps != idle) & (ns == idle);
	

	//Switches check if 1st shock is done
	always_ff@(posedge clk) begin
		if (reset) 
			firstDone <= 0;
		else if (finalStatus)
			firstDone <= 1;
		else
			firstDone <= firstDone;
	end
	
	//Check for Rosc
	always_ff@(posedge clk) begin
		if (reset)
			rosc <= 0;
		else if (finalStatus & firstDone)
			rosc <= 1;
		else
			rosc <= rosc;
	end	
	
	
	
	//Counting Late Shocks
	always_ff@(posedge clk) begin
		if (reset | timerClear)
			lateCounted <= 0;
		else if ((ps == shock) & shockLate)
			lateCounted <= 1;
		else
			lateCounted <= lateCounted;
	end
	
	
	//ErrorCodes
	always_comb begin
		if ((ps== analyzing) && cpr)
			errorCode = 2'b01;
		else if (((ps == analyzing) | (ps == noShock)) & shockPulse)
			errorCode = 2'b10;
		else if ((ps == shock) & shockLate & ~lateCounted)
			errorCode = 2'b10;
		else
			errorCode = 2'b00;
	end
	
	
	
	//Lights
	
	
	//HEX Lights
	always_comb begin
		case(ps)
			analyzing: showBolt = 2'b11;
			shock:     showBolt = 2'b01;
			noShock:   showBolt = 2'b10;
			default:   showBolt = 2'b00;
		endcase
	end


endmodule

module analyze_testbench();
	logic clk, reset, start;
	logic [3:0] KEY;
	logic finalStatus, rosc;
	logic [1:0] errorCode, showBolt;
	
	analyze #(.ANALYZE(4), .NOSHOCK(4), .SHOCKLATE(6)) dut (.clk, .reset, .start, .finalStatus, .errorCode, .KEY, .showBolt, .rosc);
	
	parameter period = 100;
	
	initial begin
		clk <= 0;
		forever #(period/2) clk <= ~clk;
	end
	
	initial begin
		KEY <= 4'b1111; start <= 0; reset <= 1;	@(posedge clk);
		reset <= 0;@(posedge clk);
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
		start <= 1; @(posedge clk);
		start <= 0; KEY <= 4'b1011; @(posedge clk); //Ana
		@(posedge clk);
		@(posedge clk);
		KEY <= 4'b1111; @(posedge clk);
		@(posedge clk);
		@(posedge clk);
		@(posedge clk);		
		@(posedge clk);
		@(posedge clk);
		KEY <= 4'b1110;@(posedge clk);
		@(posedge clk);
		KEY <= 4'b1111;@(posedge clk);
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
		start <= 1;@(posedge clk);
		start <= 0; KEY <= 4'b1110; @(posedge clk);
		@(posedge clk);
		@(posedge clk);
		@(posedge clk);
		@(posedge clk);
		@(posedge clk);
		@(posedge clk);
		KEY <= 4'b1111; @(posedge clk);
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
		