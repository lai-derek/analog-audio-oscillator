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

The software converts the observed control settings into electrical parameters and estimates the resulting oscillation frequency.

    Circuit photograph
            ↓
    CNN control recognition
            ↓
    Potentiometer angle and switch states
            ↓
    Estimated resistance and timing capacitance
            ↓
    Interpolation across simulated circuit configurations
            ↓
    Predicted frequency and uncertainty range

The frequency model uses a provisional calibration based on five resistance measurements and a precomputed LTspice sweep covering 50 resistance values across all four switch configurations. Predicted ranges account for angular uncertainty, capacitor tolerances, and the unverified switch-to-capacitor mapping.

### Example prediction

| Parameter | Value |
|---|---:|
| Left switch | OFF |
| Right switch | OFF |
| Potentiometer angle | 66.2° |
| Estimated resistance | 0.35 kΩ |
| Resistance range | 0–0.83 kΩ |
| Predicted frequency | 645 Hz |
| Predicted frequency range | 545–759 Hz |

The frequency range is a simulation estimate. Bench measurements are pending.

[Frequency prediction](docs/tone-prediction.md) · [Component specifications and measurements](hardware/parts-and-measurements.md) · [Potentiometer calibration](data/calibration/potentiometer/README.md)

## Verification

The physical circuit demonstrates adjustable pitch, waveform generation, buzzer suppression, and LED fading. 

[Setup, reproduction, and verification](docs/verification.md)
