# Committed `s01` sample (576 × 768)

This folder is the small `576 × 768` processed sample of session `s01` committed
directly in Git so tests and overlay inspection work without downloading the
full release archive. All 40 images belong to the **training split**.

For the full three-session dataset (including full-resolution
originals for `s01`, `s02`, and `s03`, plus `calibration/` and `label-repeat/`),
download `oscillator-cv-dataset-v1.zip` from GitHub Release
[`cnn-v1`](https://github.com/derek-l8/vision-configured-analog-oscillator/releases/tag/cnn-v1).

## Contents

- `images/`: 40 RGB JPEGs, each `576 × 768` pixels (about 7.4 MB total).
- `manifest.json`: image IDs, capture targets, switch states, and relative paths.
- `annotations.json`: manual board-axis, potentiometer-center, and pointer-tip labels.

Labels use working-image pixels: `x` increases right, `y` increases down. The
board axis runs from `axis_tail` (buzzer end) to `axis_head` (power-module end).
`S_LEFT` and `S_RIGHT` name the switches in portrait view; `1` is ON (toward the
power module) and `0` is OFF (toward the buzzer).

## Image preparation and privacy

Working images were normalized to portrait and resized before training. These
copies preserve decoded RGB pixels exactly; JPEG application and comment
segments (EXIF, XMP, IPTC, ICC) were removed without recompression.

Original manual labels were clicked in original-resolution zoom
(`original-resolution-zoom-v1`) and stored in working-image coordinates. Both
manifest paths point to the `576 × 768` image relative to the manifest's
directory, so its transform is identity.

## Inspect or read more

- Inspect label overlays and run tests: [Verification guide](../../docs/verification.md#inspect-the-committed-s01-sample).
- Full CV pipeline, results, and JSON contract: [Computer vision](../../docs/computer-vision.md).
- Capture protocol and release dataset layout: [Dataset protocol](../README.md).
