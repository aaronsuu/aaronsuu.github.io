// A unified driver for the 16x16 LED display expansion boards.
// Supports both the 2-Color (Red/Green) and Expansion RGB boards.
// Read below for an overview of the parameters and ports.
//
// IMPORTANT ABSTRACTION NOTE: You should write your logic arrays using standard 
// Active-High logic (1 = ON, 0 = OFF). This driver automatically handles the 
// required Active-Low inversion (~) right before sending signals to the physical GPIO pins.
//
// PARAMETERS:
// ==============================================================================
// FREQDIV:   Sets the scanning speed (how often the display cycles through rows).
//            The CLK input divided by 2^(FREQDIV) is the interval at which the 
//            driver switches rows. 
// ColorMode: Sets the hardware target. 
//            0 = Red/Green board logic.
//            1 = Expansion RGB board logic.
//
// PORTS:
// ==============================================================================
// GPIO_1:      (Output) The 36-pin GPIO1 header, as on the DE1-SoC board.
// RedPixels:   (Input)  A 16x16 array of logic items corresponding to the red pixels.
// GrnPixels:   (Input)  A 16x16 array of logic items corresponding to the green pixels.
// BluPixels:   (Input)  A 16x16 array of logic items corresponding to the blue pixels. 
//              (Note: This port is safely ignored by the hardware if ColorMode is 0.)
// EnableCount: (Input)  Whether to continue moving through the rows.
// CLK:         (Input)  The system clock.
// RST:         (Input)  Resets the display driver. Required during startup before use.
// ==============================================================================
// Dev Note:  This device works optimally with a system clock speed 97.7 kHz. For EE 271 
//            assignments, in the DE1_SoC.sv file, assign "SYSTEM_CLOCK" to clk[8]
//            if using the provided clock_divider module.

module LEDDriver #(
    parameter FREQDIV = 0, 
    parameter ColorMode = 0 // 0 = Red/Green, 1 = RGB
) (
    output logic [35:0] GPIO_1,
    input  logic [15:0][15:0] RedPixels,
    input  logic [15:0][15:0] GrnPixels,
    input  logic [15:0][15:0] BluPixels,
    input  logic EnableCount, 
    input  logic CLK, 
    input  logic RST
);
  
    logic [(FREQDIV + 7):0] Counter;
    logic [3:0] RowSelect;
    logic [3:0] ColSelect;
    assign RowSelect = Counter[(FREQDIV + 7):(FREQDIV + 4)];
    assign ColSelect = Counter[(FREQDIV + 3):FREQDIV];
    assign GPIO_1[35:32] = RowSelect;
    assign GPIO_1[31:28] = ColSelect;

    always_ff @(posedge CLK) begin
        if (RST) Counter <= 'b0;
        else if (EnableCount) Counter <= Counter + 1'b1;
    end
 
    generate
        if (ColorMode == 1) begin : gen_rgb_mode
        // RGB LOGIC     
        assign GPIO_1[27:25] = ~{ RedPixels[RowSelect][ColSelect],     
                                  GrnPixels[RowSelect][ColSelect], 
                                  BluPixels[RowSelect][ColSelect] }; 
        assign GPIO_1[24:0]  = '0;              
        end 

        else begin : gen_rg_mode
        // Red/Green LOGIC
        assign GPIO_1[27:26] = ~{ RedPixels[RowSelect][ColSelect], 
                                  GrnPixels[RowSelect][ColSelect] };
        assign GPIO_1[25]    = '1;
        assign GPIO_1[24:0]  = '0; 
        end
    endgenerate
 
endmodule


module LEDDriver_test #(
    parameter ColorMode = 0 
) (
    input  logic CLK, 
	 input  logic RST,
    input  logic [3:0] KEY,
    output logic [15:0][15:0] RedPixels,
    output logic [15:0][15:0] GrnPixels,
    output logic [15:0][15:0] BluPixels 
);

    always_comb begin
        // KEY0 - RESET
        if (RST) begin
            RedPixels = '0;
            GrnPixels = '0;
            BluPixels = '0;
        end

        // KEY1 - 'W' LOGO
        else if (~KEY[1]) begin            
            RedPixels = '1;

            BluPixels[0]  = 16'b1110000000000111;
            BluPixels[1]  = 16'b1110000000000111;
            BluPixels[2]  = 16'b1110000000000111;
            BluPixels[3]  = 16'b1110000000000111;
            BluPixels[4]  = 16'b0111000000001110;
            BluPixels[5]  = 16'b0111000000001110;
            BluPixels[6]  = 16'b0111000000001110;
            BluPixels[7]  = 16'b0111000000001110;
            BluPixels[8]  = 16'b0011100110011100;
            BluPixels[9]  = 16'b0011100110011100;
            BluPixels[10] = 16'b0011101111011100;
            BluPixels[11] = 16'b0011101111011100;
            BluPixels[12] = 16'b0001111001111000;
            BluPixels[13] = 16'b0001111001111000;
            BluPixels[14] = 16'b0000110000110000;
            BluPixels[15] = 16'b0000110000110000;

            GrnPixels = ~BluPixels;
        end

        // KEY2 - HUSKY
        else if (~KEY[2]) begin
            RedPixels[0]  = 16'b0000000000000000;
            RedPixels[1]  = 16'b0001000000001000;
            RedPixels[2]  = 16'b0011100000011100;
            RedPixels[3]  = 16'b0011100000011100;
            RedPixels[4]  = 16'b0011001111001100;
            RedPixels[5]  = 16'b0010011111100100;
            RedPixels[6]  = 16'b0000111111110000;
            RedPixels[7]  = 16'b0001100110011000;
            RedPixels[8]  = 16'b0011100110011100;
            RedPixels[9]  = 16'b0011111111111100;
            RedPixels[10] = 16'b0111111001111110;
            RedPixels[11] = 16'b0111011001101110;
            RedPixels[12] = 16'b0011001111001100;
            RedPixels[13] = 16'b0001100110011000;
            RedPixels[14] = 16'b0001111001111000;
            RedPixels[15] = 16'b0000111111110000;

            GrnPixels[0]  = 16'b1100111111110011;
            GrnPixels[1]  = 16'b1101011111101011;
            GrnPixels[2]  = 16'b1010101111010101;
            GrnPixels[3]  = 16'b1010000000000101;
            GrnPixels[4]  = 16'b1010001111000101;
            GrnPixels[5]  = 16'b1010011111100101;
            GrnPixels[6]  = 16'b1100111111110011;
            GrnPixels[7]  = 16'b1001100110011001;
            GrnPixels[8]  = 16'b1011100110011101;
            GrnPixels[9]  = 16'b0011111111111100;
            GrnPixels[10] = 16'b0111111001111110;
            GrnPixels[11] = 16'b0111011001101110;
            GrnPixels[12] = 16'b1011001001001101;
            GrnPixels[13] = 16'b1001100000011001;
            GrnPixels[14] = 16'b1100111001110011;
            GrnPixels[15] = 16'b1100000110000011;

            BluPixels[0]  = 16'b1100111111110011;
            BluPixels[1]  = 16'b1101011111101011;
            BluPixels[2]  = 16'b1011101111011101;
            BluPixels[3]  = 16'b1011100000011101;
            BluPixels[4]  = 16'b1011001111001101;
            BluPixels[5]  = 16'b1010011111100101;
            BluPixels[6]  = 16'b1100111111110011;
            BluPixels[7]  = 16'b1001110111011001;
            BluPixels[8]  = 16'b1011111111111101;
            BluPixels[9]  = 16'b0011111111111100;
            BluPixels[10] = 16'b0111111001111110;
            BluPixels[11] = 16'b0111011001101110;
            BluPixels[12] = 16'b1011001111001101;
            BluPixels[13] = 16'b1001100110011001;
            BluPixels[14] = 16'b1100111001110011;
            BluPixels[15] = 16'b1100000000000011;
        end

        // KEY3 - 'THE MOUNTAIN IS OUT'
        else if (~KEY[3]) begin 
            RedPixels[0]  = 16'b0000000000000000;
            RedPixels[1]  = 16'b0000000000000000;
            RedPixels[2]  = 16'b0000001100000000;
            RedPixels[3]  = 16'b0000111110000000;
            RedPixels[4]  = 16'b0011111111000000;
            RedPixels[5]  = 16'b0111111111110000;
            RedPixels[6]  = 16'b1111111111111100;
            RedPixels[7]  = 16'b1111111111111110;
            RedPixels[8]  = 16'b1111111111111111;
            RedPixels[9]  = 16'b1111111111111111;
            RedPixels[10] = 16'b1011111111111111;
            RedPixels[11] = 16'b0001001110111101;
            RedPixels[12] = 16'b0100100000001000;
            RedPixels[13] = 16'b0000000000010001;
            RedPixels[14] = 16'b1000001000000000;
            RedPixels[15] = 16'b0001000001000100;

            GrnPixels[0]  = 16'b0000000000000000;
            GrnPixels[1]  = 16'b0000000000000000;
            GrnPixels[2]  = 16'b0000001100000000;
            GrnPixels[3]  = 16'b0000111110000000;
            GrnPixels[4]  = 16'b0011011011000000;
            GrnPixels[5]  = 16'b0110010010110000;
            GrnPixels[6]  = 16'b0010100100101100;
            GrnPixels[7]  = 16'b0001001101000110;
            GrnPixels[8]  = 16'b0011011010011101;
            GrnPixels[9]  = 16'b0100000000010000;
            GrnPixels[10] = 16'b0100000000000000;
            GrnPixels[11] = 16'b1110110011000010;
            GrnPixels[12] = 16'b1111111111110111;
            GrnPixels[13] = 16'b1111111111111111;
            GrnPixels[14] = 16'b1111111111111111;
            GrnPixels[15] = 16'b1111111111111111;

            BluPixels[0]  = 16'b1111111111111111;
            BluPixels[1]  = 16'b1111111111111111;
            BluPixels[2]  = 16'b1111111111111111;
            BluPixels[3]  = 16'b1111111111111111;
            BluPixels[4]  = 16'b1111111111111111;
            BluPixels[5]  = 16'b1111111111111111;
            BluPixels[6]  = 16'b1111111111111111;
            BluPixels[7]  = 16'b1111111111111111;
            BluPixels[8]  = 16'b1111111111111111;
            BluPixels[9]  = 16'b0111111111111111;
            BluPixels[10] = 16'b0001101110111101;
            BluPixels[11] = 16'b0100100101011000;
            BluPixels[12] = 16'b0010010010010001;
            BluPixels[13] = 16'b1000101000100010;
            BluPixels[14] = 16'b0101010101010101;
            BluPixels[15] = 16'b1010001010101000;
        end

        // DEFAULT - COLOR PATTERN
        else begin
            RedPixels[0]  = 16'b1111111110000000;
            RedPixels[1]  = 16'b1111111100000000;
            RedPixels[2]  = 16'b1111000000000000;
            RedPixels[3]  = 16'b1111100000000000;
            RedPixels[4]  = 16'b1111110000000000;
            RedPixels[5]  = 16'b1111111000000000;
            RedPixels[6]  = 16'b1111111100000000;
            RedPixels[7]  = 16'b1111111110000000;
            RedPixels[8]  = 16'b1011111111000000;
            RedPixels[9]  = 16'b0011111111100000;
            RedPixels[10] = 16'b0011111111110000;
            RedPixels[11] = 16'b0011111111111000;
            RedPixels[12] = 16'b0011111111111100;
            RedPixels[13] = 16'b0011111111111100;
            RedPixels[14] = 16'b0000000000000000;
            RedPixels[15] = 16'b0000000000000000;

            GrnPixels[0]  = 16'b0000000000000000;
            GrnPixels[1]  = 16'b0000000000000000;
            GrnPixels[2]  = 16'b0011111111111100;
            GrnPixels[3]  = 16'b0011111111111100;
            GrnPixels[4]  = 16'b0001111111111100;
            GrnPixels[5]  = 16'b0000111111111100;
            GrnPixels[6]  = 16'b0000011111111100;
            GrnPixels[7]  = 16'b0000001111111101;
            GrnPixels[8]  = 16'b0000000111111111;
            GrnPixels[9]  = 16'b0000000011111111;
            GrnPixels[10] = 16'b0000000001111111;
            GrnPixels[11] = 16'b0000000000111111;
            GrnPixels[12] = 16'b0000000000011111;
            GrnPixels[13] = 16'b0000000000001111;
            GrnPixels[14] = 16'b0000000011111111;
            GrnPixels[15] = 16'b0000000111111111;

            BluPixels[0]  = 16'b0000000001111111; 
            BluPixels[1]  = 16'b0000000011111111;
            BluPixels[2]  = 16'b0000111111111111;
            BluPixels[3]  = 16'b0000011111111111;
            BluPixels[4]  = 16'b0010001111111111;
            BluPixels[5]  = 16'b0011000111111111;
            BluPixels[6]  = 16'b0011100011111111;
            BluPixels[7]  = 16'b0011110111111110;
            BluPixels[8]  = 16'b0111111110111100;
            BluPixels[9]  = 16'b1111111100011100;
            BluPixels[10] = 16'b1111111110001100;
            BluPixels[11] = 16'b1111111111000100;
            BluPixels[12] = 16'b1111111111100000;
            BluPixels[13] = 16'b1111111111110000;
            BluPixels[14] = 16'b1111111100000000;
            BluPixels[15] = 16'b1111111000000000;
        end
    end

endmodule