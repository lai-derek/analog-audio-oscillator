# Inspecting and rerunning the project

This page is for readers who want to examine the circuit model, data, or code
behind the demonstrations. Watching the videos and reading the results requires
no installation.

## LTspice reference run

Open [analog-oscillator-v8.asc](../ltspice/analog-oscillator-v8.asc) in LTspice
(the reference used version 26.0.2) and select **Run**. The saved directives set
`Rp = 5.1 kΩ`, open timing switches as `Cadd1 = Cadd2 = 1 pF`, and a 12-second
transient with a simulated button hold from 6–7 seconds.

Probe `O1` and `FILT` for the raw and filtered waveforms, and `ENV` for the
envelope. Current through `RBUZ` is the modeled buzzer current. Open the
**SPICE Error Log** to inspect the `.meas` results and compare them with
[simulation-results.txt](../ltspice/simulation-results.txt).
The [circuit notes](circuit-design.md#interpreting-the-simulation) describe model assumptions.

## Computer-vision evidence

The final two-stage pipeline, training settings, `s03` evaluation results,
label-repeatability study, limitations, and JSON contract are documented in
[computer-vision.md](computer-vision.md).

The trained weights (`stage1-locator.pt`, `dial-crop.pt`, `switch-crop.pt`,
`SHA256SUMS`) and full three-session dataset (`oscillator-cv-dataset-v1.zip`,
CC BY 4.0) are published on GitHub Release
[`cnn-v1`](https://github.com/lai-derek/analog-audio-oscillator/releases/tag/cnn-v1).
A small `576 × 768` sample of session `s01` is also committed in Git at
[`data/pilot-s01/`](../data/pilot-s01/README.md) so label overlays and unit
tests run without downloading the archive.

### Environment

Use Windows PowerShell and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Download and extract this repository, or clone it with Git. Run the commands from
the repository root, where `pyproject.toml` is located. `uv` manages Python 3.12
and the locked dependencies, including PyTorch and OpenCV:

```powershell
$repo = (Resolve-Path .).Path
if (-not (Test-Path .\pyproject.toml)) { throw 'Run from the repository root.' }
$env:UV_PYTHON_INSTALL_DIR = Join-Path $repo '.uv\python'
$env:UV_CACHE_DIR = Join-Path $repo '.uv\cache'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $repo '.venv-cv'
uv python install 3.12
if ($LASTEXITCODE -ne 0) { throw 'Python installation failed.' }
uv sync --locked --python 3.12
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
.\.venv-cv\Scripts\python.exe -m oscillator_cv --help
```

To update an existing copy, get the latest version (`git pull`, or download it
again), then rerun the whole block in a new PowerShell window. Include the `$env:`
lines so `uv` updates `.venv-cv` instead of creating a separate `.venv`.

All examples use CPU by default. Generated files under `runs/` and environment
directories stay ignored by Git.

### Run the tests

```powershell
.\.venv-cv\Scripts\python.exe -m pytest
```

The tests use synthetic fixtures, the committed `s01` sample, and the
schema-v2 prediction fixtures in `tests/fixtures/predict/`. They run on CPU and
do not train a full model.

### Try the frequency predictor

This example uses a saved CNN prediction and the bundled LTspice table.
It runs without the model weights, the photo archive or a simulator.

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv predict-tone tests\fixtures\predict\s03_p01_l0_r0_085.json
```

Check that the output shows both switches OFF, a 66.2° dial angle and
`table: ltspice`. See [tone prediction](tone-prediction.md) for the expected
frequency range and simulation assumptions.

### Verify and run the release models

Download `stage1-locator.pt`, `dial-crop.pt`, `switch-crop.pt`, `SHA256SUMS`,
and `oscillator-cv-dataset-v1.zip` from release `cnn-v1`. Verify the checkpoint
checksums (see [computer-vision.md](computer-vision.md#release-assets-cnn-v1)),
unzip the dataset to `<dataset_root>`, then evaluate on `s03`:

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

Expected headline metrics match [Evaluation results (`s03`)](computer-vision.md#evaluation-results-s03):
`40/40` exact switch configurations, `40/40` dial angles within `10°`, median
error `2.65°`, mean `3.93°`, max `9.25°`.

To run inference on a single photo:

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv predict <dataset_root>\s03\originals\s03_p01_l0_r0_085.jpg `
  --stage1-checkpoint stage1-locator.pt `
  --pot-checkpoint dial-crop.pt `
  --switch-checkpoint switch-crop.pt `
  --output runs\predict-001\result.json `
  --overlay runs\predict-001\overlay.jpg
```

The output matches the schema-v2 JSON contract documented in
[computer-vision.md](computer-vision.md#predict-json-contract-schema-v2).

To regenerate the label-repeatability summary:

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv label-repeat-report `
  <dataset_root>\label-repeat\s03-label-repeat.json `
  --evaluation runs\s03-eval\evaluation.json
```

To retrain all three checkpoints with the final settings and evaluate on `s03`
(uses a new output directory; not verified bit-for-bit):

```powershell
.\.venv-cv\Scripts\python.exe scripts\reproduce_final_models.py `
  --dataset-root <dataset_root> `
  --output-dir runs\reproduce-001
```

### Inspect the committed `s01` sample

No release download is needed to inspect the `576 × 768` `s01` sample in Git:

```powershell
.\.venv-cv\Scripts\python.exe -m oscillator_cv preprocess-check data\pilot-s01\manifest.json --annotations data\pilot-s01\annotations.json --output-dir runs\public-overlays-001
```

The command reports `"images": 40` and writes one `-overlay.jpg` per photo, plus
`preprocess-report.json`, to `runs\public-overlays-001`. In each overlay, the
yellow arrow is the board axis, the green circle is the potentiometer center,
and the orange arrow points to the pointer tip; the top bar shows the label
status and switch states. Full-resolution originals are only in the release
archive.
