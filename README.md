# Vision-Configured Analog Oscillator

A hand-controlled analog sound circuit with adjustable pitch and a button-controlled
fade. The breadboard and LTspice model are complete. A computer-vision phase is in
progress to read the potentiometer and switches from photographs.

## Demonstration

[![Completed breadboard](hardware/media/completed-breadboard-web.jpg)](hardware/media/completed-breadboard.JPG)

The potentiometer and two maintained switches change the tone. Holding the button
suppresses the buzzer and fades the LED; releasing it lets both recover.

Audio is amplified with peak limiting for audibility. Click a photograph for the
full-resolution version.

**Hardware demonstration** · [▶ Watch on YouTube (0:48)](https://www.youtube.com/watch?v=ZT9Dfc7WwDQ)

[![Hardware demonstration video: click to watch on YouTube](https://img.youtube.com/vi/ZT9Dfc7WwDQ/hqdefault.jpg)](https://www.youtube.com/watch?v=ZT9Dfc7WwDQ)

**Envelope and LED close-up** · [▶ Watch on YouTube (0:04)](https://www.youtube.com/watch?v=p56R-pE1Pj4)

[![Envelope and LED close-up video: click to watch on YouTube](https://img.youtube.com/vi/p56R-pE1Pj4/hqdefault.jpg)](https://www.youtube.com/watch?v=p56R-pE1Pj4)

## Circuit operation

![Final LTspice schematic](ltspice/final-schematic.png)

The 5 V core is a two-transistor astable multivibrator. A nominal 10 kΩ
potentiometer changes the shared timing resistance. Each switch adds 100 nF to
one side of the timing network, giving four persistent configurations with
symmetric or asymmetric waveforms.

The oscillator output passes through a 2 kΩ/100 nF low-pass filter, with a nominal
cutoff near 796 Hz. Q3 isolates this signal from the output stage; Q5 drives the
passive buzzer, and Q4 controls its emitter-return path from the envelope voltage.
The button discharges a 300 µF envelope through 1 kΩ. After release, it recharges
through 10 kΩ, restoring buzzer current and LED brightness.

The main design problem was keeping the fade circuit from loading the timing
oscillator. Earlier output-control experiments altered pitch or produced little
audible effect. The final design separates timing from the output envelope.
[Design history and modeling assumptions](docs/circuit-design.md) explain those
experiments and the original physics-class prototype.

[![Physical controls](hardware/media/controls-closeup-web.jpg)](hardware/media/controls-closeup.JPG)

## Simulation results

The reference run in LTspice 26.0.2 holds the button from 6–7 seconds during a
12-second transient. It predicts strong buzzer-current suppression with little
frequency change:

| Measurement | Result |
|---|---:|
| Normal buzzer RMS current | 5.441 mA |
| Held-button buzzer RMS current | 3.094 µA |
| Recovered buzzer RMS current | 5.362 mA |
| Normal oscillator frequency | 389.428 Hz |
| Held-button oscillator frequency | 389.508 Hz |
| Simulated frequency change | 0.0204% |

![Raw and filtered oscillator waveforms](ltspice/filter-response.png)

The filtered waveform has slower edges, lower amplitude, and phase delay.

![Simulated envelope response](ltspice/envelope-response.png)

The envelope, LED current, and modeled buzzer current fall during the button hold
and recover after release. The buzzer is modeled as a resistive load, so these
results describe electrical behavior rather than acoustic loudness.

The physical build reproduces the tone controls, LED fade, and buzzer suppression
qualitatively. Oscilloscope measurements have not yet been collected.

[Editable schematic](ltspice/analog-oscillator-v8.asc) ·
[Reference measurements](ltspice/simulation-results.txt) ·
[How to rerun and inspect the evidence](docs/verification.md)

## Computer vision

A two-stage PyTorch pipeline reads the board's controls from one phone photo.
Stage 1 finds the dial and the board's rotation in a downscaled image; Stage 2
crops the dial and both switches from the full-resolution original and reads
the dial angle and switch states. It was developed with AI coding assistance.

Trained on two capture sessions (80 photos) and evaluated on a third (40
photos), it read both switches correctly on 40/40 photos and the dial within
10° on 40/40 (median error 2.65°). The third session was also used to select
the final training settings, so it is not a fully untouched test set.

The [computer-vision documentation](docs/computer-vision.md) covers the
pipeline, results, limits, and the `predict` command. Weights and the full
labeled dataset are on the [`cnn-v1` release](https://github.com/derek-l8/vision-configured-analog-oscillator/releases/tag/cnn-v1);
the [capture protocol](data/README.md) and [verification](docs/verification.md#computer-vision-evidence)
describe the data and how to run the code.

## Remaining work

- Connect `predict` output to the LTspice model to estimate the tone's frequency range
  (inputs: [parts and measurements](hardware/parts-and-measurements.md),
  [potentiometer calibration](data/calibration/potentiometer/README.md)).
- Measure the capacitors, the switch-to-capacitor mapping, and the powered circuit's frequency.

## Original prototype

The physics-class build used two alternating LEDs, a passive buzzer, one timing
potentiometer, and two momentary capacitor switches. Added capacitance lowered
the pitch far enough to make the alternating blinking visible.

[![Original physics-class prototype](hardware/history/original-prototype-web.jpg)](hardware/history/original-prototype.jpg)

**Prototype demonstration** · [▶ Watch on YouTube (0:15)](https://www.youtube.com/watch?v=NzmC0kEN6VM)

[![Original prototype demonstration video: click to watch on YouTube](https://img.youtube.com/vi/NzmC0kEN6VM/hqdefault.jpg)](https://www.youtube.com/watch?v=NzmC0kEN6VM)
