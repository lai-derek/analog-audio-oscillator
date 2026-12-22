# Tone prediction

`predict-tone` turns one computer-vision result into a predicted oscillator
frequency range:

```
predict JSON → switch states + dial angle → potentiometer resistance range (Rp)
             → added capacitors (Cadd1, Cadd2) → frequency range from a sweep table
```

Everything here is **provisional**: the angle calibration was measured by hand,
the committed frequency table comes from ngspice rather than LTspice, and there
are no powered measurements yet. The sections below say exactly which numbers
are measured and which are assumed.

## Running it

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv predict-tone result.json
.\.venv-cv\Scripts\predict-tone.exe result.json --json tone.json   # same thing, standalone entry point
```

`result.json` is the output of `oscillator-cv predict` (schema v2, see
[computer-vision.md](computer-vision.md#predict-json-contract-schema-v2)).
The dial angle must be a finite JSON number, and each switch state must be a
JSON boolean. An installed wheel includes the default model, calibration and
provisional ngspice table. In a source checkout, the defaults come from
`data/`.

Options:

| Option | Default | Purpose |
|---|---|---|
| `--table CSV` | first of `data/tone/frequency-table-ltspice.csv`, `data/tone/frequency-table-ngspice.csv` | Rp → frequency table |
| `--calibration JSON` | `data/calibration/potentiometer/angle-calibration.json` | angle → Rp calibration |
| `--model JSON` | `data/tone/tone-model.json` | uncertainties, tolerances, switch mapping, correction factor |
| `--correction F` | value in the model file (`1.0`) | override the frequency correction factor |
| `--json PATH` | none | also write the full prediction as JSON (`-` prints only JSON) |

Sweep metadata records a SHA-256 digest of its CSV with LF line endings.
If the digest disagrees, the predictor rejects the table and metadata pair.
A custom CSV with missing or older, unhashed metadata is treated as a
provisional table from an unknown simulator.

The module (`src/oscillator_cv/tone.py`) uses only the standard library and
does not import the CNN code.

### Fixture results (provisional ngspice table)

| Fixture | Switches | Dial | Rp nominal / typical (±7°) / bound (±13°) | Frequency nominal | Angle only, bound | With ±10% capacitors, bound |
|---|---|---:|---|---:|---:|---:|
| `s03_p00_l1_r1_083` | left ON, right ON | 46.6° (low dead zone) | 0 / 0–0 / 0–0.11 kΩ | 338 Hz | 332–338 Hz | 302–376 Hz |
| `s03_p01_l0_r0_085` | left OFF, right OFF | 66.2° | 0.35 / 0.10–0.61 / 0–0.83 kΩ | 645 Hz | 600–683 Hz | 545–759 Hz |

Example output line:

```
left OFF, right OFF, dial 66.2° → Rp 0.00–0.83 kΩ → 645 Hz (545–759 Hz)
```

The headline shows the bound Rp range and the combined (angle bound +
capacitor tolerance) frequency range. The full text output and the JSON also
give the typical-error range, the capacitor-only range, warnings, and the list
of assumptions.

## Step 1: angle → resistance

Calibration data lives in
[`data/calibration/potentiometer/angle-calibration.json`](../data/calibration/potentiometer/angle-calibration.json)
(`provisional: true`). Replace that file to change the calibration; no code
change is needed. It holds:

- **Points:** the five hand-measured angles with the multimeter readings from
  [`resistance.csv`](../data/calibration/potentiometer/resistance.csv).

  | Photo | Angle (°) | R (Ω) | Used in fit |
  |---|---:|---:|---|
  | IMG_3784 | 30.9 | 1 | no (low end stop) |
  | IMG_3785 | 90.8 | 1220 | yes |
  | IMG_3786 | 184.9 | 4750 | yes |
  | IMG_3787 | 266.3 | 7620 | yes |
  | IMG_3788 | 330.7 | 9450 | no (high end stop) |

- **Method:** `linear`, `R = 36.50 × θ − 2064`, clamped to `[0, 9450] Ω`
  (least squares through the middle three points gives 36.494 and −2063.3).
  Setting `method` to `interpolate` uses piecewise-linear interpolation through
  the points instead.
- **Dead zones:** 30.9–56.5° reads 0 Ω and 315.5–330.7° reads 9450 Ω. The fitted
  electrical travel is 56.5–315.5° (259°; the datasheet's nominal electrical
  angle is 280°, another sign the calibration is rough).
- **Wraparound:** the dial cannot point between the high stop (330.7°) and the
  low stop (30.9° + 360°). Angles are unwrapped at the middle of that gap
  (0.8°), so 359° and 0.5° both count as near the high stop and 5° counts as
  near the low stop. An angle inside the gap triggers a warning, and an
  uncertainty arc that crosses 0.8° can include both end values.

**Uncertainty:** the Rp range is the lowest and highest Rp over the arc
`θ ± (CNN error + convention offset)`:

| Case | CNN error | Convention offset | Half-width |
|---|---:|---:|---:|
| Bound | ±10° (all 40 `s03` photos were within 10°; max 9.25°) | ±3° | ±13° |
| Typical | ±4° (`s03` mean absolute error 3.93°, median 2.65°) | ±3° | ±7° |

The convention offset is there because the hand angles run from the slit's far
end to the orange tip, while the CNN measures from the dial center. These
numbers live in `data/tone/tone-model.json` and the calibration file.

## Step 2: switches → Cadd1, Cadd2

An OFF switch is 1 pF and an ON switch is 100 nF (`104K`), as in the schematic.
Which slide switch connects `Cadd1` (C4, across C1) and which connects `Cadd2`
(C5, across C2) has **not been measured**. The default mapping is left → Cadd1,
right → Cadd2 (`switch_mapping` in `tone-model.json`, `verified: false`).

**Swap check:** the two halves are only nominally symmetric. O1 also drives the
R5/C3 filter and the Q3 buffer, so swapping which side gets the extra capacitor
changes the simulated frequency by up to **3.5%** (mean 1.7%) across the Rp
sweep (`swap_check` in the table's `.json`). Because that is not negligible,
while the mapping is unverified a result with exactly one switch ON uses both
table rows and reports the union. After the continuity check, set `left` and
`right` to the measured capacitors and `verified: true`.

## Step 3: resistance → frequency

`predict-tone` interpolates linearly in a pre-computed table (`Rp, s_left,
s_right, freq_hz`, Rp in ohms). Table rows are keyed by the sweep's own
assumption (`s_left` = Cadd1 ON, `s_right` = Cadd2 ON). Each CSV has a sidecar
`.json` that records the simulator, version, settings, and checks.

Frequency ranges:

- **Angle:** min/max of the table over the Rp range (table points inside the
  range are included, so a non-monotonic curve is handled).
- **Capacitors:** the timing capacitors are `104K` (±10%, untested). Scaling all
  capacitors by `k` scales the period by `k`, so `f` moves to `f / (1 ± 0.10)`:
  −9.1% / +11.1%. The sweep's corner check confirmed that rule to within 0.015%
  (C1, C2, C3 and the ON switch capacitors scaled together by 0.9 and 1.1).
  Capacitors drifting in opposite directions give a smaller shift than this
  all-same-direction corner.
- **Combined:** worst case. Take the angle-bound range (over both mappings when
  unverified), then divide the low end by 1.10 and the high end by 0.90.
- **Resistors:** 10 kΩ and 1 kΩ parts measured nominal and are fixed. The
  untested ±1% parts (R5, R7, R8, R9, R13, R15) moved `f` by at most 0.02% when
  scaled together by 0.99 and 1.01, so they are not added to the range. Only
  those two corners were run, not every combination.
- **Transistors:** generic NPN models, not PN2222. **This error is unknown** and
  is not in any range.
- **Correction factor:** `frequency_correction_factor` in `tone-model.json`
  (default `1.0`) multiplies every frequency. Once a powered measurement exists,
  set it to `measured / predicted` for a known setting.

## The sweep and the tables

[`scripts/sweep_frequency.py`](../scripts/sweep_frequency.py) runs the circuit
once per point instead of once per photo. For each run it edits a copy of
`ltspice/analog-oscillator-v8.asc`:

- button pulse removed (`VBTN` held at 0 V, button released);
- `.tran` shortened to 0.2 s (same `gear`/`gmin`/`cshunt` options, same `.ic`);
- `.meas tsweep` times 10 periods of `V(O1)` at 2.5 V starting at 50 ms;
  `freq_hz = 10 / tsweep`;
- Rp at 50 points from 1 Ω to 9.45 kΩ (1 Ω instead of 0 because a 0 Ω SPICE
  resistor is invalid; the meter read 1 Ω at the end stop), for all four switch
  combinations.

Starting the window at 50 ms matched a window at 2 s to within 0.02% at both
ends of the sweep (Rp = 1 Ω both OFF, and Rp = 9.45 kΩ both ON), so the slow
300 µF envelope charge does not matter here.

### Committed table: ngspice (provisional)

`data/tone/frequency-table-ngspice.csv` was produced with **ngspice 42** in the
cloud. LTspice was not available there. The script converts the `.asc` to a
netlist with a small built-in converter (`--dump-netlist` prints it), and adds
`.model NPN NPN` because ngspice has no built-in default NPN. The table is
marked `provisional: true` and **is not the LTspice result**.

As a cross-check, ngspice gives 389.425 Hz at the reference setting (Rp =
5.1 kΩ, both switches OFF) against 389.428 Hz in
[`ltspice/simulation-results.txt`](../ltspice/simulation-results.txt), a 0.001%
difference. That suggests the default NPN parameters match closely here, but it
is one operating point, not a full comparison.

| Rp | both OFF | left ON | right ON | both ON |
|---:|---:|---:|---:|---:|
| 1 Ω | 683.3 Hz | 468.9 Hz | 452.7 Hz | 338.1 Hz |
| 4.82 kΩ | 397.6 Hz | 267.4 Hz | 263.5 Hz | 198.4 Hz |
| 9.45 kΩ | 302.9 Hz | 202.4 Hz | 200.9 Hz | 151.3 Hz |

### Regenerating the reference table with LTspice (Windows)

From the repository root in PowerShell, with LTspice installed:

```powershell
uv run --with "PyLTSpice>=5" python scripts\sweep_frequency.py --simulator ltspice --checks
```

This writes `data\tone\frequency-table-ltspice.csv` and its `.json`.
`predict-tone` uses that table automatically because it comes first in
`tables` in `tone-model.json`. PyLTSpice is imported only inside the script;
it is not a project dependency. If LTspice is not found, add
`--exe "C:\Program Files\ADI\LTspice\LTspice.exe"` (adjust to your install).
Each point launches LTspice once, so the 200-point sweep plus about 100 check
runs takes several minutes. The script cannot read the LTspice version, so
record it from **Help > About** in the `.json` before committing. `--work-dir
runs\tone-sweep` keeps the per-run files for inspection.

To regenerate the ngspice table: `python scripts/sweep_frequency.py --simulator
ngspice --checks` (needs `ngspice` on `PATH`).

## What is measured and what is assumed

| Item | Value | Status |
|---|---|---|
| Pot total resistance | 9.45 kΩ | measured |
| Pot calibration resistances | 1, 1220, 4750, 7620, 9450 Ω | measured |
| Pot calibration angles | 30.9, 90.8, 184.9, 266.3, 330.7° | provisional, hand-measured, different convention |
| Linear fit and dead zones | 36.50 Ω/°, −2064 Ω; 56.5° / 315.5° | derived from provisional angles |
| Convention offset | ±3° | estimate |
| CNN angle error | ±10° bound, ±4° typical | from `s03` (which also guided model selection) |
| 10 kΩ, 1 kΩ resistors | nominal | measured |
| Other resistors | ±1% | datasheet, untested |
| Timing capacitors | 100 nF ±10% | datasheet, untested |
| Switch OFF / ON | 1 pF / 100 nF | model assumption; contact resistance ignored |
| Switch → capacitor mapping | left → Cadd1, right → Cadd2 | unverified; matters by up to 3.5% |
| Transistors | generic NPN | error unknown |
| Frequency table | ngspice 42 | provisional, not LTspice |
| Correction factor | 1.0 | default; no powered measurement |
