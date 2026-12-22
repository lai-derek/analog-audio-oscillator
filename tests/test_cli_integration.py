from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image
import torch


def run_cli(tmp_path: Path, *arguments: str) -> dict:
    completed = subprocess.run(
        [sys.executable, "-m", "oscillator_cv", *arguments],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def test_every_cli_command(tmp_path: Path) -> None:
    plan = tmp_path / "capture-plan.csv"
    capture = run_cli(tmp_path, "capture-plan", "--output", str(plan))
    assert capture["images"] == 120
    assert capture["sessions"] == 3

    originals = tmp_path / "originals"
    originals.mkdir()
    source = originals / "fixture.jpg"
    Image.new("RGB", (80, 60), (230, 230, 215)).save(source)
    processed = tmp_path / "processed"
    manifest = tmp_path / "manifest.json"
    imported = run_cli(
        tmp_path,
        "import-images",
        str(originals),
        "--output-dir",
        str(processed),
        "--manifest",
        str(manifest),
        "--width",
        "32",
        "--height",
        "48",
    )
    assert imported["images_imported"] == 1

    script = tmp_path / "annotation-script.json"
    script.write_text(
        json.dumps(
            {
                "annotations": [
                    {
                        "image_id": "fixture",
                        "status": "valid",
                        "axis_tail": [16, 43],
                        "axis_head": [16, 5],
                        "pot_center": [14, 20],
                        "pot_tip": [22, 20],
                        "s_left_on": 0,
                        "s_right_on": 1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    annotations = tmp_path / "annotations.json"
    annotated = run_cli(
        tmp_path, "annotate", str(manifest), "--output", str(annotations), "--script", str(script)
    )
    assert annotated["annotations_written"] == 1
    overlay_dir = tmp_path / "overlays"
    checked = run_cli(
        tmp_path,
        "preprocess-check",
        str(manifest),
        "--annotations",
        str(annotations),
        "--output-dir",
        str(overlay_dir),
    )
    assert checked["images"] == 1

    train_dir = tmp_path / "train"
    trained = run_cli(
        tmp_path,
        "train",
        "--synthetic",
        "--samples",
        "4",
        "--image-width",
        "32",
        "--image-height",
        "48",
        "--base-channels",
        "2",
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--seed",
        "23",
        "--output-dir",
        str(train_dir),
    )
    checkpoint = Path(trained["checkpoint"])
    assert checkpoint.exists()
    assert torch.load(checkpoint, weights_only=True)["training_seed"] == 23

    resumed_dir = tmp_path / "resume"
    resumed = run_cli(
        tmp_path,
        "train",
        "--synthetic",
        "--samples",
        "4",
        "--image-width",
        "32",
        "--image-height",
        "48",
        "--base-channels",
        "2",
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--resume",
        str(checkpoint),
        "--seed",
        "23",
        "--output-dir",
        str(resumed_dir),
    )
    resumed_checkpoint = Path(resumed["checkpoint"])
    assert "0002" in resumed_checkpoint.name

    evaluation = run_cli(
        tmp_path,
        "evaluate",
        str(resumed_checkpoint),
        "--synthetic",
        "--samples",
        "4",
        "--batch-size",
        "2",
        "--seed",
        "23",
    )
    assert evaluation["images"] == 4
    from oscillator_cv.stage2 import PotCropCNN, SwitchCropCNN

    pot_model = PotCropCNN(base_channels=2, crop_size=32)
    pot_checkpoint = tmp_path / "pot-crop-final.pt"
    torch.save(
        {"format_version": 1, "base_channels": 2, "crop_size": 32, "model_state": pot_model.state_dict()},
        pot_checkpoint,
    )
    sw_model = SwitchCropCNN(base_channels=2, crop_size=32)
    sw_checkpoint = tmp_path / "switch-crop-final.pt"
    torch.save(
        {"format_version": 1, "base_channels": 2, "crop_size": 32, "model_state": sw_model.state_dict()},
        sw_checkpoint,
    )

    prediction_path = tmp_path / "prediction.json"
    overlay_path = tmp_path / "overlay.jpg"
    prediction = run_cli(
        tmp_path,
        "predict",
        str(source),
        "--stage1-checkpoint",
        str(resumed_checkpoint),
        "--pot-checkpoint",
        str(pot_checkpoint),
        "--switch-checkpoint",
        str(sw_checkpoint),
        "--output",
        str(prediction_path),
        "--overlay",
        str(overlay_path),
    )
    assert prediction["schema_version"] == 2
    assert prediction["image"] == str(source)
    assert set(prediction["models"]) == {"stage1", "dial", "switch"}
    assert set(prediction["potentiometer"]) == {
        "angle_deg", "angle_convention", "center_xy", "tip_xy", "coordinate_space"
    }
    assert set(prediction["switches"]) == {"left", "right"}
    assert json.loads(prediction_path.read_text(encoding="utf-8")) == prediction
    assert overlay_path.is_file()
