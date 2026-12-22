# Analog Audio Oscillator with Computer Vision

A 5 V analog audio oscillator inspired by DJ controls, built with discrete transistors and passive components. A custom computer vision pipeline reads the physical controls from a single photograph and predicts the oscillator's frequency using circuit simulation.

## Demonstration

[![Analog audio oscillator](hardware/media/completed-breadboard-web.jpg)](https://www.youtube.com/watch?v=ZT9Dfc7WwDQ)

[▶ Hardware demonstration (0:48)](https://www.youtube.com/watch?v=ZT9Dfc7WwDQ) · [Envelope and LED close-up (0:04)](https://www.youtube.com/watch?v=p56R-pE1Pj4)
## Analog Circuit

The oscillator uses a two-transistor astable multivibrator with three types of physical controls.

- A potentiometer continuously adjusts the timing resistance and pitch.
- Two slide switches independently add 100 nF timing capacitors, changing the frequency and waveform symmetry.
- A push button controls an RC envelope that fades the buzzer and LED.

An RC low-pass filter with a nominal cutoff of 796 Hz attenuates higher-frequency components of the oscillator waveform. A transistor buffer isolates the timing network from the buzzer driver and envelope circuit, minimizing pitch changes during fading.

The circuit was designed and simulated in LTspice before physical implementation.

[Final schematic](ltspice/final-schematic.png) · [Circuit design and history](docs/circuit-design.md) · [LTspice model](ltspice/analog-oscillator-v8.asc) · [Simulation results](ltspice/simulation-results.txt)

## Computer Vision

A two-stage computer vision pipeline uses three custom convolutional neural networks trained from scratch in PyTorch.

1. **Localization:** A full-image CNN estimates board orientation and locates the potentiometer using keypoint heatmaps.
2. **Control recognition:** Two specialized CNNs process crops from the original-resolution photograph to determine the potentiometer angle and classify both switches.

The dataset consists of 120 manually annotated photographs across three capture sessions, covering ten potentiometer positions and all four switch configurations. Geometric and photometric augmentation introduce variation in framing, rotation, lighting, and focus during training.

| Metric | Result |
|---|---:|
| Training images | 80 |
| Evaluation images | 40 |
| Both switches correctly identified | 40/40 |
| Potentiometer angle within 10° | 40/40 |
| Median angular error | 2.65° |
| Maximum angular error | 9.25° |
| Manual annotation repeatability | 1.28° RMS |

The evaluation session also informed the selection of the final training settings. Performance was evaluated on approximately overhead photographs of the same physical circuit.

[Architecture, training, and evaluation](docs/computer-vision.md) · [Dataset and capture protocol](data/README.md) · [Model weights and dataset](https://github.com/lai-derek/analog-audio-oscillator/releases/tag/cnn-v1)

## Frequency Prediction

![Stage 1 locates the dial and switch regions on the board. Stage 2 reads 66.2 degrees and both switches OFF. The LTspice model estimates 645 Hz with a range of 545 to 759 Hz.](docs/photo-to-tone.png)

The dial angle gives an estimated resistance using five calibration readings. The switch states select a curve from an LTspice sweep of 50 resistance values across four switch configurations. The range accounts for angle uncertainty, capacitor tolerances, and the unverified switch wiring. Bench validation is pending.

### Try a photo

After [setup](docs/verification.md#environment), put the [three `.pt` weights](https://github.com/lai-derek/analog-audio-oscillator/releases/tag/cnn-v1) in the repository root. Use an overhead photo of this circuit with the power module at the top and the whole board in frame.

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv predict-photo photo.jpg --output-dir runs/example
```

The command prints the control readings and estimated frequency. Open `runs/example/prediction.png` to see both stages. To reproduce the example above, use `s03/originals/s03_p01_l0_r0_085.jpg` from the release archive.

[Frequency prediction](docs/tone-prediction.md) · [Component specifications and measurements](hardware/parts-and-measurements.md) · [Potentiometer calibration](data/calibration/potentiometer/README.md)

## Verification

The physical circuit demonstrates adjustable pitch, waveform generation, buzzer suppression, and LED fading. 

[Setup, reproduction, and verification](docs/verification.md)
