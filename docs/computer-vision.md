# Computer Vision Pipeline and Results

This document describes the final two-stage computer-vision pipeline that reads
the breadboard oscillator's controls from a saved photograph. The [tone predictor](tone-prediction.md) uses these settings to estimate frequency from an LTspice sweep.

## What it reads

Given a full-resolution JPEG of this fixed breadboard, the pipeline predicts:

- **Board rotation** relative to upright portrait orientation (power module at
  top, buzzer at bottom), in degrees.
- **Potentiometer angle** in `[0, 360)`, plus dial center and orange pointer-tip
  coordinates in `576 × 768` working-image pixels.
- **Left and right switch states** (`on`: `true` / `false`) and ON probabilities.

The pipeline targets one fixed physical build photographed unpowered with the
momentary button released. It is not a general breadboard detector.

## Pipeline architecture

Inference runs in two stages:

1. **Stage 1 (`MultiTaskCNN`, 389,782 parameters):** runs on the `576 × 768`
   letterboxed working image. Uses `base_channels=16`, GroupNorm, and a `4 × 4`
   switch pooling grid. Only the **dial-center heatmap** and normalized sin/cos
   **board-rotation head** are used by Stage 2; the Stage 1 tip heatmap and
   switch logits are unused.
2. **Stage 2 (full-resolution crops):** reads the EXIF-normalized portrait
   original (`3024 × 4032` for the dataset photos):
   - **Dial (`PotCropCNN`, 118,610 parameters):** `base_channels=16`, GroupNorm.
     Takes a `128 × 128` crop covering `±36` working pixels around the Stage 1
     dial center and outputs two `64 × 64` heatmaps (dial center and orange tip),
     decoded by quadratic log-space subpixel argmax.
   - **Switches (`SwitchCropCNN`, 146,417 parameters, shared by both switches):**
     `base_channels=16`, GroupNorm. Takes `96 × 96` crops covering `±34` working
     pixels centered at fixed board-relative offsets from the Stage 1 dial
     center, rotated by the Stage 1 board angle: `(-47, +90)` working pixels for
     the left switch and `(+4, +90)` for the right switch. Outputs one logit per
     switch, thresholded at sigmoid probability `>= 0.5`.

**Why two stages:** at `576 × 768`, the potentiometer pointer spans only a few
pixels. Cropping directly from the 12 MP original gives the pointer roughly 10×
more pixels while keeping each Stage 2 network small.

### Control conventions

- **Dial angle:** vector from dial center to orange tip, degrees
  counterclockwise from board `+x` (board upright = power module at top of
  image), with board rotation removed, wrapped to `[0, 360)`. The orange tape
  marks one end of the screwdriver slit, which otherwise looks symmetric from
  both ends (180° ambiguity).
- **Switches:** `left` and `right` refer to the portrait view. `on = true` (`1`)
  means the actuator points toward the power module (top); `on = false` (`0`)
  means it points toward the buzzer (bottom).
- **Board rotation:** ordered axis from `axis_tail` (buzzer end) to `axis_head`
  (power-module end); upright is `0°`.

## Data and labels

The dataset contains 3 independent iPhone capture sessions (`s01`, `s02`, `s03`),
120 photos total (12 MP rear-camera JPEGs, `4032 × 3024` in either orientation; one `s01` photo is `5712 × 4284`). Each session covers a full grid
of 10 approximate dial stops (45°–315° in 30° increments) × 4 switch
combinations = 40 photos.

| Session | Photos | Role in final models | `split` field in release manifest |
|---|---:|---|---|
| `s01` | 40 | Training | `train` |
| `s02` | 40 | Training | `validation` (original plan label; combined into `train` when training) |
| `s03` | 40 | Evaluation | `test` |

The final models were trained on `s01` + `s02` (80 photos, 160 switch crops) and
evaluated on `s03` (40 photos).

Manual labels (`pot_annotation_method: "original-resolution-zoom-v1"`) record:

- Board axis points (`axis_tail`, `axis_head`).
- Dial center (`pot_center`) and orange tip (`pot_tip`), clicked on an
  original-resolution zoom.
- Binary switch states (`s_left_on`, `s_right_on`).

Coordinates are stored in `576 × 768` working-image pixels (`x` right, `y` down).
All published photos have metadata stripped except the EXIF `Orientation` tag,
which the loader uses; JPEG image data is byte-identical to the camera originals.

## Augmentation

All augmentation is applied on the fly each epoch:

| Model | Geometric augmentation | Photometric augmentation |
|---|---|---|
| Stage 1 (`MultiTaskCNN`) | Whole-image rotation `±8°`, scale `0.80–1.08×`, translation `±48` px (retried up to 10× to keep dial keypoints ≥ 16 px and axis points ≥ 4 px inside bounds); constant gray/tinted border (p=0.6) or reflect border | Gaussian blur (p=0.4, k=3 or 5, σ=0.4–1.1), gamma `0.75–1.35`, contrast `0.75–1.25`, brightness `±0.10`, per-channel gain `0.92–1.08`, directional shadow gradient (p=0.7, low `0.42–0.80`, high `0.95–1.08`), Gaussian noise (p=0.5, σ=0.005–0.022) |
| Dial crop (`PotCropCNN`) | Center jitter `±10` working px, crop half-size scale `0.84–1.20×`, rotation `±180°` | Gaussian blur (p=0.45, k=3 or 5, σ=0.3–1.0), gamma `0.70–1.40`, contrast `0.70–1.30`, brightness `±0.12`, per-channel gain `0.90–1.10`, directional shadow gradient (p=0.75, low `0.40–0.80`, high `0.95–1.08`), Gaussian noise (p=0.5, σ=0.005–0.025) |
| Switch crop (`SwitchCropCNN`) | Center jitter `±10` working px, crop half-size scale `0.84–1.20×`, rotation `±6°`, horizontal flip (p=0.5) | Same as dial crop |

Horizontal flip on switch crops preserves vertical ON (top) / OFF (bottom)
orientation while varying adjacent components.

## Training settings

All models are trained from scratch with Adam and seed `11`:

| Model | Epochs | Batch size | Learning rate / schedule | Loss |
|---|---:|---:|---|---|
| Stage 1 (`MultiTaskCNN`) | 40, then 20 more (`--resume`) | 4 | `1e-3` (epochs 1–40), `3e-4` (epochs 41–60) | MSE orientation + BCE switches + spatial KL heatmap (`spatial-kl-v1`) |
| Dial (`PotCropCNN`) | 80 | 8 | `1e-3`, cosine annealing to `1e-4` | Spatial KL heatmap |
| Switch (`SwitchCropCNN`) | 120 | 8 | `1e-3`, cosine annealing to `2e-4` | BCE with logits |

`scripts/reproduce_final_models.py` runs all four stages and the `s03`
evaluation using these settings. A full retrain has not been verified
bit-for-bit; the script uses the same settings rather than guaranteeing identical
weights.

## Evaluation results (`s03`)

Results below come from running `evaluate-stage2` with the scrubbed release
photos and release weights (matching the original pre-scrub evaluation):

| Metric | Value |
|---|---:|
| Photos evaluated | 40 |
| Exact switch configuration (both switches correct) | 40/40 (100%) |
| Left switch / right switch accuracy | 40/40 each (max OFF prob `0.0025`, min ON prob `0.9994`) |
| Dial angle within `10°` | 40/40 |
| Dial angle within `15°` | 40/40 |
| Dial angle median error | `2.65°` |
| Dial angle mean error (MAE) | `3.93°` |
| Dial angle max error | `9.25°` (`s03_p01_l0_r1_088`) |
| Board rotation MAE | `0.84°` |
| Dial center mean error | `1.25` working px |
| Dial tip mean error | `1.09` working px |

s03 was also used to select the final training settings; it was not a fully untouched test set.

## Labeling repeatability

To separate model error from manual click noise, 10 selected `s03` photos were
labeled 3 times each (30 trials total) in shuffled order so repeats of the same
photo never appeared back-to-back. Earlier labels were hidden, and the zoom
window shifted randomly by up to `±6` working pixels per trial. Saved board axes
were reused, so the spread measures only the dial clicks.

- **Center-to-tip angle** (the model's convention): pooled RMS deviation
  **`1.28°`** (`3σ = 3.84°`).
- **Model vs repeat mean** on those 10 photos: **8/10** within `3σ` (`3.84°`),
  **2/10** beyond `3σ` (`s03_p00_l1_r0_082`: `7.03°`; `s03_p08_l1_r0_114`:
  `6.29°`).

| Photo | Repeat mean (°) | Repeat RMS dev (°) | Saved label − mean (°) | Model error vs saved (°) | Model error vs mean (°) |
|---|---:|---:|---:|---:|---:|
| `s03_p00_l1_r0_082` | 40.30 | 2.03 | +0.07 | 6.96 | 7.03 |
| `s03_p04_l1_r0_098` | 152.52 | 0.92 | −3.80 | 1.05 | 2.75 |
| `s03_p06_l1_r0_106` | 226.09 | 1.51 | +3.82 | 3.65 | 0.17 |
| `s03_p07_l0_r1_112` | 243.62 | 2.26 | −2.14 | 1.44 | 0.70 |
| `s03_p07_l1_r1_111` | 244.25 | 1.04 | −1.32 | 1.32 | 2.64 |
| `s03_p08_l1_r0_114` | 290.93 | 0.13 | −3.91 | 2.38 | 6.29 |
| `s03_p09_l0_r0_117` | 325.70 | 0.99 | +4.07 | 2.25 | 1.82 |
| `s03_p09_l0_r1_120` | 328.01 | 0.21 | −3.02 | 2.44 | 0.58 |
| `s03_p09_l1_r0_118` | 327.62 | 1.04 | +0.57 | 4.39 | 3.82 |
| `s03_p09_l1_r1_119` | 325.99 | 0.84 | +0.95 | 2.00 | 2.95 |

For reference, the same study also recorded a far-slit-end click (not used by
the model); the far-slit-to-tip angle pooled RMS deviation was `0.87°`.

## Input conditions and limitations

- **Framing:** the whole board must be visible with a small margin, framed like
  the training photos (portrait 4:3 with power module at top, or landscape with
  power module on left).
- **Distance sensitivity:** switch-crop offsets are fixed in working pixels
  (`(-47, +90)` and `(+4, +90)` from the Stage 1 dial center). Photos taken
  noticeably closer (about `1.1×` or more) or farther than the training framing
  are outside the trained range. On the five potentiometer-calibration photos
  (`IMG_3784.JPG`–`IMG_3788.JPG`), which were taken about `1.5×` closer and at an
  angle, the switch crops land above the switches and dial angles are off by
  `10–62°`.
- **`predict` vs `evaluate-stage2`:** `evaluate-stage2` feeds Stage 1 the saved
  `576 × 768` JPEG, whereas `predict` letterboxes the full-resolution original
  in memory. Small JPEG/resize differences can nudge outputs slightly; on one
  `s03` photo a near-tie in the center heatmap shifted the angle by ~`6°`.
- **Scope:** predictions are raw model outputs with no confidence calibration or
  rejection thresholds. Only one physical build (unpowered, button released) is
  supported.

## How to run

Environment setup uses `uv` and Python 3.12; see
[Verification: Environment](verification.md#environment).

### Release assets (`cnn-v1`)

Download assets from GitHub Release
[`cnn-v1`](https://github.com/lai-derek/analog-audio-oscillator/releases/tag/cnn-v1):

| File | Size | SHA-256 |
|---|---:|---|
| `stage1-locator.pt` | 1,576,397 B | `11b19afb4da0eade8a7a0e8c52c4c36fdc21fc4e0f36b11f7a2fee776ee71f59` |
| `dial-crop.pt` | 485,647 B | `1902d7f6a5ab66f68dbaa46edbb403c2bc876028dd2d8883095c23d227c09989` |
| `switch-crop.pt` | 595,157 B | `5656c78bcd115539da043942d8e9f6ded92c42b727ed73f06c02110fd2fc4a7c` |
| `SHA256SUMS` | 244 B | Checksums for the three `.pt` files above |
| `oscillator-cv-dataset-v1.zip` | ~260.5 MB uncompressed | Dataset (`s01/`, `s02/`, `s03/`, `calibration/`, `label-repeat/`, CC BY 4.0) |

Verify checkpoint checksums from the folder containing the downloaded `.pt` files
and `SHA256SUMS`:

```powershell
Get-Content SHA256SUMS | ForEach-Object {
  $expected, $name = $_ -split '\s+', 2
  $actual = (Get-FileHash $name -Algorithm SHA256).Hash.ToLower()
  if ($actual -ne $expected) { throw "SHA-256 mismatch for $name" }
  Write-Output "OK  $name"
}
```

On Linux or macOS: `sha256sum -c SHA256SUMS`.

### Run prediction on one photo

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv predict photo.jpg `
  --stage1-checkpoint stage1-locator.pt `
  --pot-checkpoint dial-crop.pt `
  --switch-checkpoint switch-crop.pt `
  --output result.json `
  --overlay overlay.jpg
```

Pass `--device cuda` to use a GPU; default is `cpu`.

For a worked example, use `s03/originals/s03_p01_l0_r0_085.jpg` from the
extracted archive as the input photo. Both switches should read OFF and the
dial should read about 66°. Then [estimate the frequency](#for-the-circuit-model)
from `result.json`.

### Evaluate on `s03`

With `oscillator-cv-dataset-v1.zip` extracted to `<dataset_root>`:

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv evaluate-stage2 `
  --stage1-checkpoint stage1-locator.pt `
  --pot-checkpoint dial-crop.pt `
  --switch-checkpoint switch-crop.pt `
  --manifest <dataset_root>\s03\manifest.json `
  --annotations <dataset_root>\s03\labels.json `
  --split test `
  --output-dir runs\s03-eval
```

### Reproduce the label-repeat report

`s03-label-repeat.json` stores its manifest and label paths relative to its own
folder:

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv label-repeat-report `
  <dataset_root>\label-repeat\s03-label-repeat.json `
  --evaluation runs\s03-eval\evaluation.json
```

### Retrain from the published dataset

```powershell
.\.venv-cv\Scripts\python.exe scripts\reproduce_final_models.py `
  --dataset-root <dataset_root> `
  --output-dir runs\reproduce-001
```

`--output-dir` must not already exist. The script combines `s01` and `s02` as
`train`, runs Stage 1 (40 + 20 epochs) and Stage 2 (80 dial + 120 switch
epochs), and evaluates on `s03`.

## `predict` JSON contract (schema v2)

| Field | Type | Description |
|---|---|---|
| `schema_version` | int | Always `2` |
| `image` | string | Image argument passed to `predict` |
| `models.stage1`, `.dial`, `.switch` | object | Checkpoint `file` basename and `sha256` hex digest |
| `board_rotation_deg` | float | Estimated board rotation relative to upright portrait, degrees |
| `potentiometer.angle_deg` | float \| null | Dial angle in `[0, 360)`, or `null` if predicted center equals tip |
| `potentiometer.angle_convention` | string | Human-readable definition of `angle_deg` |
| `potentiometer.center_xy` | `[float, float]` | Predicted dial center in `coordinate_space` |
| `potentiometer.tip_xy` | `[float, float]` | Predicted orange tip in `coordinate_space` |
| `potentiometer.coordinate_space` | string | `"576x768 working image"` for the release Stage 1 model |
| `switches.left.on`, `switches.right.on` | bool | `true` = ON (toward power module), `false` = OFF (toward buzzer) |
| `switches.left.probability_on`, `switches.right.probability_on` | float | Raw sigmoid probability in `[0, 1]` |
| `input_conditions` | string | Framing note reminding callers of the trained range |

Example (`tests/fixtures/predict/s03_p01_l0_r0_085.json`):

```json
{
  "schema_version": 2,
  "image": "s03_p01_l0_r0_085.jpg",
  "models": {
    "stage1": {
      "file": "stage1-locator.pt",
      "sha256": "11b19afb4da0eade8a7a0e8c52c4c36fdc21fc4e0f36b11f7a2fee776ee71f59"
    },
    "dial": {
      "file": "dial-crop.pt",
      "sha256": "1902d7f6a5ab66f68dbaa46edbb403c2bc876028dd2d8883095c23d227c09989"
    },
    "switch": {
      "file": "switch-crop.pt",
      "sha256": "5656c78bcd115539da043942d8e9f6ded92c42b727ed73f06c02110fd2fc4a7c"
    }
  },
  "board_rotation_deg": 0.08,
  "potentiometer": {
    "angle_deg": 66.22,
    "angle_convention": "dial center to orange tip; degrees counterclockwise from board +x (power module at top), board rotation removed; range [0, 360)",
    "center_xy": [292.03, 256.57],
    "tip_xy": [297.39, 244.37],
    "coordinate_space": "576x768 working image"
  },
  "switches": {
    "left": {
      "on": false,
      "probability_on": 0.0
    },
    "right": {
      "on": false,
      "probability_on": 0.0
    }
  },
  "input_conditions": "Whole board visible with a small margin, framed like the training photos; other framings are outside the trained range."
}
```

A second fixture is checked in at
[`tests/fixtures/predict/s03_p00_l1_r1_083.json`](../tests/fixtures/predict/s03_p00_l1_r1_083.json).

## For the circuit model

Run the following command on the saved prediction to estimate the resistance and frequency ranges.

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv predict-tone result.json
```

- **Vision output:** `predict` JSON schema v2 above — read
  `potentiometer.angle_deg`, `switches.left.on`, and `switches.right.on`.
  Sample outputs live in [`tests/fixtures/predict/`](../tests/fixtures/predict/s03_p01_l0_r0_085.json).
- **Parts, tolerances, and open checks:**
  [`hardware/parts-and-measurements.md`](../hardware/parts-and-measurements.md)
  (includes measured `R6` total resistance `9.45 kΩ` and the remaining
  no-power continuity check identifying which slide switch connects `C4` vs
  `C5`).
- **Potentiometer resistance calibration:**
  [`data/calibration/potentiometer/README.md`](../data/calibration/potentiometer/README.md)
  and [`resistance.csv`](../data/calibration/potentiometer/resistance.csv) (5
  points from `1 Ω` to `9450 Ω`). The [provisional calibration](../data/calibration/potentiometer/angle-calibration.json) uses angles measured by hand.
- **LTspice schematic:**
  [`ltspice/analog-oscillator-v8.asc`](../ltspice/analog-oscillator-v8.asc),
  parameterized by `.param Rp=...`, `.param Cadd1=...`, and `.param Cadd2=...`
  (reference run: `Rp=5.1k`, `Cadd1=1p`, `Cadd2=1p`).

The switch-to-capacitor mapping and powered frequency measurements remain unverified.
