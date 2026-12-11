// Top-level module that defines the I/Os for the DE1-SoC board.
module DE1_SoC #(parameter WINDOW=300000000, ANALYZE=500000000, NOSHOCK=500000000, SHOCKLATE=500000000, CHECKTIME = 500000000, AEDCYCLES=3'b010) (HEX0, HEX1, HEX2, HEX3, HEX4, HEX5, KEY, SW, LEDR, GPIO_1, RST, CLOCK_50);
    output logic [6:0]  HEX0, HEX1, HEX2, HEX3, HEX4, HEX5;
    output logic [9:0]  LEDR;
    input  logic [3:0]  KEY;
    input  logic [9:0]  SW;
    output logic [35:0] GPIO_1;
	 output logic RST;
    input logic CLOCK_50;

    // Turn off HEX displays

   
    /* System base clock: Set to 97.7 kHz (50 MHz / 2**(8+1)).
    ========================================================================== */
    logic [31:0] clk;
    logic SYSTEM_CLOCK;
   
    clock_divider divider (.clock(CLOCK_50), .divided_clocks(clk));
     
    assign SYSTEM_CLOCK = clk[8]; // 97.7 kHz clock signal	 
   
    /* If you notice flickering, set SYSTEM_CLOCK faster.
       However, this may reduce the brightness of the LED board. */
  
    /* LED board driver: 16 x 16 arrays representing each LED color.
    ========================================================================== */
    logic [15:0][15:0]RedPixels; 
    logic [15:0][15:0]GrnPixels;
    logic [15:0][15:0]BluPixels;
	 
    // Reset - toggle this on startup
    assign RST = SW[9];
   
    /* Master Color Mode: Change this value to switch between Red/Green (0) and RGB (1).
       Both the Driver and test will adjust based on this parameter.
    ========================================================================== */
    localparam BOARD_COLOR_MODE = 1;
   
    /* Standard LED Driver instantiation - set once and 'forget it'. 
       See LED_Driver.sv for more info. Do not modify unless you know what you are doing! 
       Remember, changing parameters in this top-level overwrite that of LED_Driver.sv
    ========================================================================== */
    LEDDriver #(
        .FREQDIV(0), 
        .ColorMode(BOARD_COLOR_MODE) 
    ) Driver (
        .CLK(SYSTEM_CLOCK), 
        .RST(RST), 
        .EnableCount(1'b1), 
        .RedPixels(RedPixels), 
        .GrnPixels(GrnPixels), 
        .BluPixels(BluPixels),
        .GPIO_1(GPIO_1)
    );
	
	
	 //State Machine
	enum {ready, check, cpr, breaths, aed, finish} ps, ns;
	 
	logic anyKey;
	logic checkKey;
	logic compPulse, breathPulse, swAED, swEnd;
	 
	 //Inputs
   userIn anyBtn    (.out(anyKey), .reset(RST), .in(~KEY[3] | ~KEY[2] | ~KEY[1] | ~KEY[0]), .clk(CLOCK_50));
   userIn compBtn   (.out(compPulse), .reset(RST), .in(~KEY[2]), .clk(CLOCK_50));
   userIn breathBtn (.out(breathPulse), .reset(RST), .in(~KEY[1]), .clk(CLOCK_50));
   userIn aedSwitch (.out(swAED), .reset(RST), .in(SW[0]), .clk(CLOCK_50));
   userIn endSwitch (.out(swEnd), .reset(RST), .in(SW[1]),.clk(CLOCK_50));	 
	userIn checkBtn (.out(checkKey), .reset(RST), .in(!KEY[3]), .clk(CLOCK_50));
	 
	logic [8:0] bpm;
	logic compKey, cycle;
	 //CPR
	 
   always_comb begin
       if((ps == check) | (ps == cpr))
           compKey = KEY[2];
       else
           compKey = 1'b1;
   end
	 
	compressionAndCount #(.WINDOW(WINDOW)) compress(.clk(CLOCK_50), .reset(RST), .KEY(compKey), .bpm, .cycle);
	
	//Cycle Counting
	logic [2:0] cycleCount;
	logic cycleReset;
	assign cycleReset = RST | (ps == aed);
	counter #(.WIDTH(3)) cycleCounter (.out(cycleCount), .incr(cycle), .reset(cycleReset), .clk(CLOCK_50));
	
	logic breathDone, breathFault;
	breathCount breathUnit (.clk(CLOCK_50), .reset(RST), .KEY(KEY[1]), .active(ps == breaths), .cprActive(ps == cpr), .done(breathDone), .fault(breathFault));

	logic aedStart, finalStatus, rosc;
	logic [1:0] errorCode, showBolt, lastError;
	assign aedStart = (ps != aed) & (ns == aed);
	analyze #(.ANALYZE(ANALYZE), .NOSHOCK(NOSHOCK), .SHOCKLATE(SHOCKLATE)) aedMod(.clk(CLOCK_50), .reset(RST), .start(aedStart), .KEY, .finalStatus, .errorCode, .showBolt, .rosc);

   always_comb begin
        if (swEnd)
            ns = finish;
        else if (swAED & (ps != aed))
            ns = aed;
        else begin
            case (ps)
                ready: if (checkKey) ns = check;
                      else ns = ready;
                check: if (compPulse) ns = cpr;
                       else ns = check;
                cpr: if (cycle) ns = breaths;
                        else ns = cpr;
                breaths: if (breathDone) begin 
							
                     if (rosc) ns = finish;
                         else if (cycleCount == AEDCYCLES) ns = aed;
                          else ns = cpr;
                     end
                     
							else ns = breaths;
                aed:if (finalStatus) ns = cpr;
                     else ns = aed;
                finish: ns = finish;
                default: ns = ready;
            endcase
        end
    end
	
	
	
    always_ff @(posedge CLOCK_50) begin
        if (RST)
            ps <= ready;
        else
            ps <= ns;
    end
	 
//Output logic
	logic [3:0] hexStatus;
	logic [8:0] hexValue, faultTotal;
	logic hexShowValue;
	logic [2:0] boardCode;
	logic [5:0][4:0] faultCounts;

	

	always_comb begin
		case (ps)
			ready: begin
				hexStatus    = 4'b0001; // rDy
				hexValue     = bpm;
				hexShowValue = 1'b0;
				boardCode    = 3'b111;
			end
			check: begin
				hexStatus = 4'b0010; // Chc
				hexValue = bpm;
                hexShowValue = 1'b0;
                boardCode    = 3'b000;
            end
			cpr: begin
				hexStatus    = 4'b0011; // CPr
				hexValue = bpm;
				hexShowValue = 1'b1;
				boardCode = 3'b100;
			end
			breaths: begin
				hexStatus = 4'b0100; // br
				hexValue = bpm;
				hexShowValue = 1'b1;
				boardCode = 3'b110;
			end
			aed: begin
					case (showBolt)
						2'b11:hexStatus = 4'b0101; // AnA
						2'b01:hexStatus = 4'b0110; // ShC
						2'b10:hexStatus = 4'b0111; // NSh
					default:hexStatus = 4'b0000; // blank
				endcase
				hexValue = bpm;
				hexShowValue = 1'b0;
				boardCode = {1'b0, showBolt};
			end
			finish: begin
				hexStatus= 4'b1000; // End
				hexValue = faultTotal;
				hexShowValue = 1'b1;
				boardCode = 3'b101;
			end
			default: begin
					hexStatus = 4'b0000;
					hexValue = bpm;
					hexShowValue = 1'b0;
					boardCode = 3'b000;
			end
		endcase
	end
	
	masterHEX hexDisplay (.status(hexStatus), .value(hexValue), .showValue(hexShowValue), .HEX0, .HEX1, .HEX2, .HEX3, .HEX4, .HEX5);

	masterLED board (.code(boardCode), .counts(faultCounts), .red(RedPixels), .green(GrnPixels), .blue(BluPixels));

	
	//Fault
	logic slow, fast, chcLate, chcCount, chcFault, anyFault;
	logic [5:0] fault;
	logic tooSlow, tooFast;
	
	assign tooSlow = (ps == cpr) & (bpm != 9'b000000000) & (bpm < 9'b001100100);
	assign tooFast = (ps == cpr) & (bpm > 9'b001111000);
	
	assign slow = compPulse & tooSlow;
	assign fast = compPulse & tooFast;
	
	timer #(.WIDTH(29), .CYCLES(CHECKTIME)) checkTime (.done(chcLate), .clear(ps != check), .reset(RST), .clk(CLOCK_50));
	
	always_ff @(posedge CLOCK_50) begin
		if (RST | (ps != check))
			chcCount <= 1'b0;
		else if (chcLate)
			chcCount <= 1'b1;
		else
			chcCount <= chcCount;
	end
	
	assign chcFault = chcLate & ~chcCount;
	
	assign fault[0] = slow;
	assign fault[1] = fast;
	assign fault[2] = breathFault;
	assign fault[3] = chcFault;
	assign fault[4] = (errorCode == 2'b01);
	assign fault[5] = (errorCode == 2'b10);
	
	faultCount faults (.clk(CLOCK_50), .reset(RST), .errors(fault), .counts(faultCounts), .total(faultTotal), .anyFault);
	
	
	//LEDS
	logic metronomeFlash;
	
	metronome ticktick(.clk(CLOCK_50), .reset(RST), .flash(metronomeFlash));
	
	assign LEDR[0] = (ps==finish) & (faultCounts[0] != 5'b00000);
	assign LEDR[1] = (ps==finish) & (faultCounts[1] != 5'b00000);
	assign LEDR[2] = (ps==finish) & (faultCounts[2] != 5'b00000);
	assign LEDR[3] = (ps==finish) & (faultCounts[3] != 5'b00000);
	assign LEDR[4] = (ps==finish) & (faultCounts[4] != 5'b00000);
	assign LEDR[5] = (ps==finish) & (faultCounts[5] != 5'b00000);
	assign LEDR[6] = 1'b0;
	assign LEDR[7] = metronomeFlash & (ps ==cpr);
	assign LEDR[8] = tooSlow;
	assign LEDR[9] = tooFast;
	
	
endmodule



module DE1_SoC_testbench();
	logic [6:0]	HEX0, HEX1, HEX2, HEX3, HEX4, HEX5;
	logic [9:0]	LEDR;
	logic [3:0]	KEY;
	logic [9:0]	SW;
	logic [35:0]	GPIO_1;
	logic		RST;
	logic		CLOCK_50;
 
	DE1_SoC #(.WINDOW(30), .ANALYZE(4), .NOSHOCK(4), .SHOCKLATE(6), .CHECKTIME(8), .AEDCYCLES(3'b001)) dut (.HEX0, .HEX1, .HEX2, .HEX3, .HEX4, .HEX5, .KEY, .SW, .LEDR, .GPIO_1, .RST, .CLOCK_50);
 
	parameter period = 100;
 
	initial begin
	
		CLOCK_50 <= 0;
		forever #(period/2) CLOCK_50 <= ~CLOCK_50;
		
	end
 
	initial begin
		// Reset (SW[9])
		SW <= 10'b1000000000; KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		SW <= 10'b0000000000;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b0111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1101;	@(posedge CLOCK_50);	//breath before 30 compressions (inadequate breaths fault)
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);	// compression 30
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		// Breaths
		KEY <= 4'b1101;	@(posedge CLOCK_50);	// breath 1
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1101;	@(posedge CLOCK_50);	// breath 2
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		// AED 1: CPR during analysis (hands-off fault), then shock after ShC
		KEY <= 4'b1011;	@(posedge CLOCK_50);	// compression during AnA
							@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1110;	@(posedge CLOCK_50);	// deliver shock
							@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		// Cyc 2: Too Fast Fault Expected
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);	//compression 30
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		//Breaths
		KEY <= 4'b1101;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1101;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
								@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1011;	@(posedge CLOCK_50);	//compression 30
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1101;	@(posedge CLOCK_50);	//breath 1
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		KEY <= 4'b1101;	@(posedge CLOCK_50);	//breath 2
		KEY <= 4'b1111;	@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
							@(posedge CLOCK_50);
		$stop;
	end
endmodule
















