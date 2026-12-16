---
title: "Low-Level CPR/AED Basic Life Support Trainer (FPGA)"
description: "A hardware CPR coach in SystemVerilog on an Intel Cyclone V FPGA (DE1-SoC). It walks a trainee through a full adult cardiac arrest call, measures compression rate live against the 100–120 per minute guideline, runs a simulated AED, and ends with a fault chart on a 16×16 LED matrix. Fits in 899 ALUTs and 270 registers, small enough for a low-cost chip inside a basic manikin."
coverHtml: /projects/cpr-aed-trainer/cover.html
images: [/projects/cpr-aed-trainer/no-shock.jpg, /projects/cpr-aed-trainer/analyzing.jpg, /projects/cpr-aed-trainer/breaths.jpg]
keywords: [SystemVerilog, FPGA, Digital Logic Design, RTL Design, Finite State Machines, Intel Quartus Prime, ModelSim, Simulation & Verification, Testbenches, Embedded Systems, Hardware Design, Medical Devices, Healthcare Technology]
minorTags: [EE 271, DE1-SoC, Cyclone V, Basic Life Support, CPR, AED, Synchronous Design, Clock Division, LFSR, Seven-Segment Display, LED Matrix, Input Synchronization, Edge Detection, Parameterized Modules, Resource Utilization, Block Diagram, Usability Analysis, Market Analysis, EMR]
order: 1
lastUpdated: 2026-12-10
previews:
  - { label: GitHub repository, href: https://github.com/aaronsuu/sv-cpr-aed-trainer }
  - { label: Design Report (19 pages), href: /projects/cpr-aed-trainer/design-report.pdf }
  - { label: DE1_SoC.sv (top-level FSM), href: cpr-aed-trainer/DE1_SoC.sv }
  - { label: analyze.sv (AED), href: cpr-aed-trainer/analyze.sv }
  - { label: bpmCount.sv (rate measurement), href: cpr-aed-trainer/bpmCount.sv }
  - { label: faultCount.sv, href: cpr-aed-trainer/faultCount.sv }
  - { label: masterLED.sv (LED pictures), href: cpr-aed-trainer/masterLED.sv }
---

About 350,000 people have a cardiac arrest outside a hospital in the U.S. each year, and fewer than 1 in 10 survive. Bystander CPR is one of the biggest factors in whether they do, but it only helps if it is done in the right order and at the right pace. Feedback manikins that tell a trainee how they are doing exist, but they cost from about $209 for a rate-only monitor to over $2,400 for advanced models.

So I built a CPR coach from digital logic. It is written in **SystemVerilog** and runs on an **Intel Cyclone V FPGA (DE1-SoC)**. It walks a trainee through a complete adult **Basic Life Support (BLS)** call, checks their compression rate as they go, plays the part of the AED, and scores every mistake at the end. The final lab for UW EE 271 (Digital Logic & Design) asked for a working system. I chose a medical trainer because, as a licensed emergency medical responder, I know the procedure well enough to judge what good feedback looks like.

![The trainer during compressions: HEX displays show "CPr 010" for the live rate, and the 16×16 LED board shows a red heart](/projects/cpr-aed-trainer/compressions.jpg)

<div style="position: relative; width: 100%; padding-top: 56.25%; margin: 1.5rem 0;">
  <iframe src="https://www.youtube-nocookie.com/embed/7v5qe4lU6Jk" title="FPGA Based CPR/AED Basic Life Support Trainer" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen style="position: absolute; inset: 0; width: 100%; height: 100%; border: 0; border-radius: 8px;"></iframe>
</div>

### What a trainee sees

Each step of the call has its own button, so the controls match the procedure being taught. A press on KEY[2] is one compression, and a press on KEY[1] is one breath. The left HEX displays spell out which step the trainee is on (`rDy`, `Chc`, `CPr`, `br`, `AnA`, `ShC`, `NSh`, `End`). The right displays show the live compression rate. The 16×16 LED board shows a picture for each step: a red heart for CPR, a breathing icon for breaths, a pulse line while the AED analyzes, and a yellow lightning bolt when it advises a shock.

![AED advises a shock: "ShC" on the HEX displays and a yellow bolt on the LED board](/projects/cpr-aed-trainer/shock.jpg)

### How it works

**A state machine follows the real BLS sequence (FSM).** The top-level controller moves through six states: Ready, Check Breathing, CPR, Breaths, AED, and End. Compressions run in sets of 30 followed by 2 breaths, the same 30:2 ratio taught in CPR courses. Every two cycles the AED analyzes the patient, and after the second analysis the pulse returns and the scenario ends. A 4-bit linear feedback shift register (LFSR) decides whether each analysis advises a shock, so the trainee practices both outcomes.

![Scenario state machine](/projects/cpr-aed-trainer/fsm.png)

**Live rate feedback.** The rate module counts presses over a 6-second window and multiplies by 10 to get compressions per minute. Two LEDs light up if the rate is below 100 or above 120. A metronome LED blinks at exactly 110 beats per minute, the middle of the guideline range: 27,272,727 clock cycles per beat at 50 MHz. In testing, the metronome was what actually let people hold the pace.

**Six kinds of mistakes are tracked.** Compressions too slow, compressions too fast, a breath given before all 30 compressions, a breathing check longer than 10 seconds, compressions while the AED is analyzing (rescuers must keep hands off), and a shock that is late or not advised. At the end, the LED board turns into a bar chart with one row per category, so the trainee can see at a glance what to practice next.

### Design decisions

**One owner for every output.** Early on, several modules drove the same displays directly, which caused conflicts because each output can only have one driver. I rebuilt the design so information flows in one direction. Input and counting modules send short codes up to the top-level state machine. It decides what to show, and only two display modules (`masterHEX` and `masterLED`) ever touch the hardware. Adding a new screen now means drawing one pattern and giving it a code, without touching any other module.

![Block diagram: inputs flow through counting and AED modules to the main FSM, then out through the display modules](/projects/cpr-aed-trainer/block-diagram.png)

**One clock, real-world time.** All logic runs on the board's 50 MHz clock, so every timing is a simple count: a 10-second timer is 500 million cycles. Only the LED matrix gets a divided clock (about 98 kHz), because its driver needs a slower scan rate. Every button passes through a two-flip-flop synchronizer and an edge detector, so holding a button down still counts as one press.

**Parameters instead of hard-coded numbers.** Every timing (the 6-second window, the 10-second AED analysis, the check-breathing limit, cycles between analyses) is a module parameter. A testbench can shrink a 10-second wait to a few clock cycles. A future version can raise the AED interval to the real 2-minute guideline without changing any other module.

**Sized counters.** Each counter is exactly as wide as its job needs: 5 bits to count to 30 compressions, 2 bits for breaths, and 29 bits to hold 500 million cycles. The whole design uses **899 combinational ALUTs and 270 registers**, most of them in the long timers. That is small enough to run on a much cheaper FPGA or microcontroller inside an existing basic manikin.

![Quartus resource utilization by module](/projects/cpr-aed-trainer/resources.png)

### Verification

Every module has its own **ModelSim testbench** with the long timers shortened to a few cycles. The top-level testbench plays a trainee who makes every type of mistake at least once. It checks breathing too slowly, gives a breath early, presses too fast, does compressions during the analysis and delivers a shock late. Then it confirms that each fault lands in the right category and in the total. Unit testbenches cover the edge cases, such as a fault bar that must stay full at 16 or more faults instead of overflowing, and a breath counter that restarts from zero each time the Breaths state is entered.

### Limits and next steps

A pushbutton trains rhythm and procedure but not compression depth, recoil or hand placement. A production version would replace the button with a force or displacement sensor in the manikin's chest. The scenario is also fixed, so a returning user can memorize it. Varying the AED outcome and the cycle count from the LFSR would fix that cheaply.

**Stack:** SystemVerilog, Intel Quartus Prime, ModelSim, Intel Cyclone V FPGA (Terasic DE1-SoC), 16×16 RGB LED matrix, seven-segment displays

*The LED matrix driver (`LEDDriver.sv`) and `clock_divider.sv` came with the course files. Everything else, including the state machine, the AED, rate measurement, fault tracking and all the display logic, is my own design.*
