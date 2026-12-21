# Parts and Measurements

Component list for [`ltspice/analog-oscillator-v8.asc`](../ltspice/analog-oscillator-v8.asc) with reference specifications copied from the kit datasheets: **Elegoo Electronics Fun Kit (No UNO Board Included) V1.0.19.09.10** (`Datasheet/` folder). The PDFs are not copied into this repository.

## Schematic parts (`analog-oscillator-v8.asc`)

| RefDes | Schematic value | Hardware part | Source |
|---|---|---|---|
| `V1` | `5` (5 V DC) | Breadboard power supply module (MB-V2), jumper set to 5 V | Elegoo kit |
| `R1`, `R3` | `10k` | 10 kΩ, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `R2`, `R4`, `R12` | `1k` | 1 kΩ, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `R5`, `R7` | `2k` | 2 kΩ, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `R6` | `{Rp}` (5.1 kΩ ref.) | `3386P-1-103T` trimmer potentiometer (10 kΩ nominal) | Elegoo kit |
| `R8` | `20k` | 20 kΩ, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `R9` | `1Meg` | 1 MΩ, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `R10`, `R11`, `R14` | `10k` | 10 kΩ, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `R13` | `100` | 100 Ω, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `R15` | `330` | 330 Ω, 0.25 W, ±1% metal film resistor | Elegoo kit |
| `RBUZ` | `16` (16 Ω sub.) | 5 V passive buzzer (AC, 16 Ω nominal) | Elegoo kit |
| `Q1`–`Q5` | `NPN` (generic) | `PN2222` NPN bipolar transistor (TO-92) | Elegoo kit |
| `C1`, `C2`, `C3` | `100n` | 100 nF ceramic capacitor, marked `104K` | Elegoo kit |
| `C4`, `C5` | `{Cadd1}`, `{Cadd2}` (1 pF open in ref. sim) | 100 nF ceramic capacitor, marked `104K`, switched into timing network | Elegoo kit (caps); generic slide switches bought separately |
| `C6` | `300µ` | Three 100 µF aluminum electrolytic capacitors in parallel (positive to `ENV`, negative to ground) | Elegoo kit |
| `S1` | `SWMOD` | Momentary tactile push button (envelope discharge) | Elegoo kit |
| `D1` | `DRED` (approx.) | Red LED (envelope indicator) | Elegoo kit (no red-LED datasheet in kit folder) |

> **Capacitor slide switches (not modeled as separate symbols in v8):** the two maintained slide switches that connect `C4` and `C5` are generic parts bought separately with no datasheet; contact resistance is assumed negligible.

## Datasheet specifications (Elegoo V1.0.19.09.10)

### Resistors — `ELEGOO 0.25W 1% Resistor.pdf`
Royal Ohm *Precision Metal Film Fixed Resistors* (`MF-25` / `BMW4` normal size; `MF-25-S` / `BMS4` small size):
- **Power rating:** 0.25 W (1/4 W) at 70 °C (linearly derated to 0 W at +155 °C).
- **Tolerance:** ±1% per kit filename (datasheet covers ±1%, ±2%, ±5% options).
- **T.C.R. (±1% option):** ±50 ppm/°C.
- **Resistance range (±1%):** 10 Ω – 1 MΩ.
- **Max working / overload / dielectric voltage:** 250 V / 500 V / 500 V (`MF-25`); 200 V / 400 V / 400 V (`MF-25-S`).

### Potentiometer (`R6`) — `ELEGOO 3386p-1-103T Precision Potentiometer.pdf`
Bourns *3386 - 3/8" Square Trimpot Trimming Potentiometer* (Rev. 05/16), part `3386P-1-103T` (`T` = finger-adjust knob):
- **Total resistance:** 10 kΩ (code `103`).
- **Resistance tolerance:** ±10% standard.
- **Absolute minimum resistance:** 2 Ω max.
- **Contact resistance variation:** 2% or 3 Ω max. (whichever is greater).
- **Taper:** datasheet p. 2 shows a uniform resistor schematic (`1` CCW – `2` wiper – `3` CW); the word "linear" is not explicitly printed on the datasheet.
- **Adjustment (electrical) angle:** 280° nom.
- **Mechanical angle:** 310° nom.
- **Power rating:** 0.5 W at 85 °C (0 W at 125 °C), 300 V max.
- **Temperature coefficient / range:** ±100 ppm/°C; −55 °C to +125 °C.
- **Rotational life:** 200 cycles (4% ΔTR; 3% or 3 Ω CRV).
- **Resolution:** infinite.

### Ceramic capacitors (`C1`–`C5`) — `ELEGOO Ceramic Capacitor.pdf`
Vishay *Mono-Kap Dipped Radial Multilayer Ceramic Capacitors for 50–100 Vdc* (Doc. 45175, Rev. 18-Sep-06):
- **Tolerance codes:** `J` = ±5%, `K` = ±10%, `M` = ±20%, `Z` = +80/−20%.
- **Dielectric codes:** `C0G (NP0)` (±5%/±10%), `X7R` (±10%/±20%), `Y5V` (+80/−20%).
- **Marked code on build parts:** `104K` → 10 × 10⁴ pF = 100 nF (0.1 µF), `K` = ±10% tolerance, X7R dielectric.
- **Voltage rating:** the datasheet lists X7R `104` ±10% parts in both 50 Vdc (`K104K15X7RF5...`) and 100 Vdc (`K104K20X7RH5...`); the specific voltage rating in the kit is not distinguished by the datasheet alone.

### Electrolytic capacitors (`C6`, 3× 100 µF) — `ELEGOO Electrolytic Capacitor.pdf`
Multicomp *GLR Series* aluminum electrolytic capacitors (11/07/11 V1.1):
- **Capacitance tolerance:** ±20% (at +20 °C, 120 Hz).
- **Operating temperature range:** −55 °C to +105 °C.
- **Leakage current:** `I ≤ 0.01 CV` or 2 µA after 2 min at rated voltage (+20 °C).
- **Series rated voltage range:** 10–100 Vdc (part table lists 100 µF parts at 10, 16, 25, 35, 50, and 100 V; the kit's specific voltage rating is not identified here).
- **Dissipation factor (tan δ max, 120 Hz / +20 °C):** 0.12 (10 V), 0.1 (16 V), 0.08 (25 V), 0.07 (35 V), 0.06 (50 V), 0.05 (100 V).
- **Load life:** bullet text states 2,000 h at 105 °C; specification table row 8 states 5,000 h at 105 °C.

### NPN transistors (`Q1`–`Q5`) — `ELEGOO PN2222 NPN Bipolar Transistors.pdf`
Fairchild Semiconductor / ON Semiconductor *PN2222* (TO-92, Rev. A, November 2004; pinout: 1 Emitter, 2 Base, 3 Collector):
- **Absolute max ratings (T_a = 25 °C):** `V_CBO` = 60 V, `V_CEO` = 30 V, `V_EBO` = 5 V, `I_C` = 600 mA, `P_C` = 625 mW, `T_J` = 150 °C, `T_STG` = −55 to 150 °C.
- **DC current gain (`h_FE`):** min 35 at `V_CE` = 10 V, `I_C` = 0.1 mA; **100–300** at `V_CE` = 10 V, `I_C` = 150 mA (pulse test).
- **Saturation voltage (`I_C` = 500 mA, `I_B` = 50 mA):** `V_CE(sat)` ≤ 1 V, `V_BE(sat)` ≤ 2 V.
- **Transition frequency (`f_T`):** min 300 MHz (`V_CE` = 20 V, `I_C` = 20 mA, `f` = 100 MHz).

### Power supply module (`V1`) — `ELEGOO Breadboard Power Supply Module.pdf` & `ELEGOO Power Module Schematic diagram.pdf`
CircuitAttic.com *MB-V2* (May 1, 2014) and schematic dated 2017/9/21:
- **Output voltage:** 3.3 V / 5 V selectable via jumpers (independent left/right rails; set to 5 V). Output voltage tolerance/regulation accuracy is **not specified** in the datasheet.
- **Input voltage:** 6.5–9 V DC via 5.5 mm × 2.1 mm barrel plug.
- **Maximum output current:** 700 mA.
- **Regulators (schematic):** `CJT1117-5` (5 V rail, `VR1`) and `AMS1117-3.3` (3.3 V rail, `VR2`), with `M7` input diode (`D1`), `Fuse 1`, and `470R` + power LED (`D2`).

### Passive buzzer (`RBUZ`) — `Lesson 7 Passive buzzer.pdf`
- **Type:** 5 V passive buzzer, alternating current (SOT laminate tube).
- **Voltage:** 3–12 V; **Resistance:** 16 Ω (`16R`). *(Note: the PDF body text has a copy-paste heading "Specification of tact switch series".)*

### Momentary button (`S1`) — `Lesson 5 Button.pdf`
- **Rated load:** DC 12 V, 0.5 A; **Contact resistance:** ≤ 0.03 Ω; **Insulation resistance:** ≥ 100 MΩ.
- **Withstand voltage:** AC 250 V (50 Hz)/min; **Temperature:** −30 to +70 °C; **Life:** 100,000 cycles.

### Red LED (`D1`)
- **No red-LED datasheet is present** in the kit `Datasheet/` folder (only `ELEGOO White LED Datasheets.pdf` and `Lesson 4 RGB LED.pdf` exist), so forward voltage and current ratings are not listed here. LTspice uses the approximate model `.model DRED D(Is=2e-20 N=2 Rs=10)`.

### Breadboard — `ELEGOO 830 430 tie-points Breadboard.pdf`
- 830 tie points (0.1" pitch), rated 36 V / 2 A; datasheet FAQ notes typical solderless-breadboard stray capacitance of 2–25 pF per contact point.

## Tested vs untested

### TESTED (unpowered, multimeter)
- `10 kΩ` and `1 kΩ` resistors: matched nominal. These include the oscillator's timing resistors (`R1`, `R3`) and collector resistors (`R2`, `R4`); which other parts of those values were measured individually was not recorded.
- Potentiometer (`R6`, `3386P-1-103T`): total outer-pin resistance measured **9.45 kΩ**; five-point resistance calibration recorded in [`data/calibration/potentiometer/`](../data/calibration/potentiometer/README.md) (`1 Ω` to `9450 Ω`).

### UNTESTED
- All capacitors (`C1`–`C6`): no capacitance meter available; datasheet tolerances only (±10% for `104K` X7R ceramics, ±20% for GLR electrolytics).
- `2 kΩ` (`R5`, `R7`), `20 kΩ` (`R8`), `1 MΩ` (`R9`), `330 Ω` (`R15`), and `100 Ω` (`R13`) resistors.
- Transistor gain (`h_FE`) for `Q1`–`Q5`.
- Which slide switch connects which timing capacitor (`C4` vs `C5`): requires a no-power continuity check (still to do).
- Oscillator frequency, waveforms, power-rail voltage under load, and any powered behavior (planned once power is available).
