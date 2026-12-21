# Image Dataset Protocol

This directory documents capture conventions, control names, the published
three-session dataset, and the small `s01` sample committed in Git. For the
final CNN pipeline and results, see
[`docs/computer-vision.md`](../docs/computer-vision.md).

## Capture convention

- Original full-resolution JPEG from the rear 1x iPhone camera (12 MP, `4032 × 3024` in either orientation; one `s01` photo is `5712 × 4284`).
- Portrait 4:3 image with power module at the top and buzzer at the bottom.
- Landscape files with power on the left are also accepted: after EXIF
  orientation, import and prediction rotate them 90° clockwise into portrait
  before resizing. Originals remain unchanged.
- Whole breadboard and rails visible with a small margin, framed like the
  training photos (approximately 75–85% of image height).
- Captured unpowered with the momentary button released.
- Orange potentiometer pointer and both blue switch tabs unobstructed.
- Near-overhead and roughly upright, with small natural camera alignment and
  perspective variation.
- Wires, components, and colored markers fixed throughout collection.

## Control names

- `S_LEFT` (`left`) and `S_RIGHT` (`right`): physical left and right slide
  switches in the portrait reference view.
- `1` (`true`): actuator points toward the power module (ON).
- `0` (`false`): actuator points toward the buzzer (OFF).
- `P00` through `P09`: approximate requested visual dial targets, not measured
  resistance values.

| Target ID | Approx. angle | Target ID | Approx. angle |
|---|---:|---|---:|
| `P00` | 45° | `P05` | 195° |
| `P01` | 75° | `P06` | 225° |
| `P02` | 105° | `P07` | 255° |
| `P03` | 135° | `P08` | 285° |
| `P04` | 165° | `P09` | 315° |

Actual pointer angle is calculated from manual annotation: vector from dial
center to orange tip, degrees counterclockwise from board `+x` (upright portrait
frame), board rotation removed, wrapped to `[0, 360)`. The board axis runs from
`axis_tail` (buzzer/bottom) to `axis_head` (power-module/top).

## Full-session grid

Each session contains 40 photographs: 10 potentiometer positions × 4 switch
configurations (`L0R0 -> L1R0 -> L1R1 -> L0R1` at each dial stop).

| Session | Photo numbers | Role in final models | Release manifest `split` |
|---|---|---|---:|
| `s01` | 001–040 | Training | `train` |
| `s02` | 041–080 | Training | `validation` |
| `s03` | 081–120 | Evaluation | `test` |

`s02` retains `split: "validation"` from the original capture plan;
`scripts/reproduce_final_models.py` combines `s01` and `s02` into a single
80-photo `train` split and evaluates on `s03` (`split: "test"`).

Note: `s03` was also used to select the final training settings; it was not a
fully untouched test set.

Filenames use lowercase identifiers:

```text
s01_p00_l0_r0_001.jpg
s01_p00_l1_r0_002.jpg
s01_p00_l1_r1_003.jpg
s01_p00_l0_r1_004.jpg
```

## Published dataset layout

The full dataset (`oscillator-cv-dataset-v1.zip`) is published on GitHub Release
[`cnn-v1`](https://github.com/derek-l8/vision-configured-analog-oscillator/releases/tag/cnn-v1):

```text
dataset/
  README.md           # dataset card
  LICENSE             # CC BY 4.0 notice
  s01/                # 40 photos (manifest.json, labels.json, originals/, working/)
  s02/                # 40 photos (manifest.json, labels.json, originals/, working/)
  s03/                # 40 photos (manifest.json, labels.json, originals/, working/)
  calibration/        # 5 close-up potentiometer photos (IMG_3784.JPG-IMG_3788.JPG)
  label-repeat/       # s03-label-repeat.json (10 photos x 3 repeat click trials)
```

Paths inside each session's `manifest.json` are relative to that session
directory, so the archive works from any extraction location.

## Repository layout

```text
data/
  README.md
  calibration/potentiometer/  # resistance.csv (5-point ohm readings) and notes
  manifests/                  # pilot-capture-plan.csv (3-session 120-photo grid)
  pilot-s01/                  # committed 576x768 sample of s01 (40 JPEGs + labels)
  raw/                        # ignored local originals
  processed/                  # ignored local processed images
  local-annotations/          # ignored local annotations
```

## Privacy scrubbing and license

- All published photos in the release archive have metadata removed except the
  EXIF `Orientation` tag, which the loader requires. The JPEG image data is
  byte-identical to the camera originals.
- The committed `data/pilot-s01/` `576 × 768` JPEGs have all JPEG application
  and comment segments stripped without recompression.
- Dataset license: **CC BY 4.0** (attribution: Derek Lai).
- Code license: **MIT** (see repository [`LICENSE`](../LICENSE)).
