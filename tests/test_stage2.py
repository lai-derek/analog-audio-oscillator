import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from oscillator_cv.cli import main as cli_main
from oscillator_cv.geometry import make_letterbox_transform
from oscillator_cv.manifest import write_annotations, write_dataset_manifest
from oscillator_cv.model import ModelConfig, MultiTaskCNN
from oscillator_cv.stage2 import (
    POT_CROP_SIZE,
    SWITCH_CROP_SIZE,
    PotCropCNN,
    PotCropDataset,
    SwitchCropCNN,
    _rotate_point_about,
    draw_pipeline_overlay,
    extract_fullres_crop,
    load_pipeline,
    rotate_board_offset,
    run_pipeline,
)


def _save_tiny_pipeline_checkpoints(
    tmp_path: Path,
    *,
    width: int = 32,
    height: int = 48,
    pot_extra: dict | None = None,
) -> tuple[Path, Path, Path]:
    torch.manual_seed(7)
    s1_config = ModelConfig(base_channels=2, input_width=width, input_height=height, normalization="group", switch_pool_grid=4)
    s1_model = MultiTaskCNN(s1_config)
    s1_path = tmp_path / "stage1.pt"
    torch.save({"format_version": 1, "model_config": s1_config.to_dict(), "model_state": s1_model.state_dict()}, s1_path)

    pot_model = PotCropCNN(base_channels=2, crop_size=32)
    pot_payload = {
        "format_version": 1,
        "base_channels": 2,
        "crop_size": 32,
        "model_state": pot_model.state_dict(),
    }
    if pot_extra:
        pot_payload.update(pot_extra)
    pot_path = tmp_path / "pot-crop-final.pt"
    torch.save(pot_payload, pot_path)

    sw_model = SwitchCropCNN(base_channels=2, crop_size=32)
    sw_path = tmp_path / "switch-crop-final.pt"
    torch.save({"format_version": 1, "base_channels": 2, "crop_size": 32, "model_state": sw_model.state_dict()}, sw_path)
    return s1_path, pot_path, sw_path


def test_fullres_crop_and_rotation_roundtrip() -> None:
    orig = np.zeros((400, 300, 3), dtype=np.uint8)
    tf = make_letterbox_transform(300, 400, 150, 200)  # scale = 0.5
    # Place a bright dot at working (85, 92) -> original (170, 184)
    orig[184, 170] = [255, 255, 255]

    patch, window = extract_fullres_crop(orig, tf, (75.0, 100.0), half_working_px=20.0, out_size=128, angle_deg=0.0)
    cx, cy = window.working_to_crop((85.0, 92.0))
    py, px = np.unravel_index(patch.mean(axis=2).argmax(), patch.shape[:2])
    assert abs(px - cx) <= 1.0
    assert abs(py - cy) <= 1.0
    assert window.crop_to_working((cx, cy)) == pytest.approx((85.0, 92.0))

    # Also verify non-zero rotation matches _rotate_point_about sign!
    rot_patch, rot_window = extract_fullres_crop(orig, tf, (75.0, 100.0), half_working_px=20.0, out_size=128, angle_deg=12.0)
    rcx, rcy = _rotate_point_about(rot_window.working_to_crop((85.0, 92.0)), (64.0, 64.0), 12.0)
    rpy, rpx = np.unravel_index(rot_patch.mean(axis=2).argmax(), rot_patch.shape[:2])
    assert abs(rpx - rcx) <= 1.5
    assert abs(rpy - rcy) <= 1.5


def test_rotate_board_offset_convention() -> None:
    # A board rotated +90 deg CCW has its downward (+y) direction pointing right (+x).
    dx, dy = rotate_board_offset((0.0, 10.0), 90.0)
    assert dx == pytest.approx(10.0, abs=1e-5)
    assert dy == pytest.approx(0.0, abs=1e-5)


def test_stage2_models_forward_shapes() -> None:
    pot_model = PotCropCNN()
    sw_model = SwitchCropCNN()
    assert pot_model(torch.rand(2, 3, POT_CROP_SIZE, POT_CROP_SIZE)).shape == (2, 2, POT_CROP_SIZE // 2, POT_CROP_SIZE // 2)
    assert sw_model(torch.rand(2, 3, SWITCH_CROP_SIZE, SWITCH_CROP_SIZE)).shape == (2,)


def test_pot_crop_targets_stay_aligned_under_full_rotation(tmp_path: Path) -> None:
    source = tmp_path / "original.jpg"
    Image.new("RGB", (150, 200)).save(source)
    tf = make_letterbox_transform(150, 200, 150, 200)
    manifest = tmp_path / "manifest.json"
    write_dataset_manifest(
        manifest,
        [{
            "image_id": "fixture",
            "source_path": str(source),
            "working_path": str(source),
            "working_width": 150,
            "working_height": 200,
            "split": "train",
            "transform": tf.to_dict(),
        }],
    )
    labels = tmp_path / "labels.json"
    annotation = {"image_id": "fixture", "status": "valid", "pot_center": [75, 100], "pot_tip": [75, 114]}
    write_annotations(labels, {"fixture": annotation})
    dataset = PotCropDataset(manifest, labels, split="train", augment=True, rotation_deg=180.0)
    angles = []
    for _ in range(40):
        _, heatmaps, points = dataset[0]
        assert heatmaps.shape == (2, 64, 64)
        for heatmap, point in zip(heatmaps, points):
            y, x = divmod(int(heatmap.argmax()), 64)
            assert [x * 2, y * 2] == pytest.approx(point.tolist(), abs=1.0)
        vec = points[1] - points[0]
        angles.append(math.degrees(math.atan2(float(vec[1]), float(vec[0]))))
    assert max(angles) - min(angles) > 200.0
    with pytest.raises(ValueError, match="rotation_deg"):
        PotCropDataset(manifest, labels, split="train", rotation_deg=200.0)


@pytest.mark.parametrize(
    ("pot_extra", "expected_error"),
    [
        ({"slot_axis": False, "slit_tail": False}, None),
        ({"slot_axis": True, "slit_tail": False}, "slot_axis"),
        ({"slot_axis": False, "slit_tail": True}, "slit_tail"),
    ],
)
def test_load_pipeline_handles_legacy_dial_flags(
    tmp_path: Path, pot_extra: dict, expected_error: str | None
) -> None:
    s1_path, pot_path, sw_path = _save_tiny_pipeline_checkpoints(tmp_path, pot_extra=pot_extra)
    if expected_error is None:
        pipeline = load_pipeline(s1_path, pot_path, sw_path)
        assert pipeline.pot.heatmap_head.out_channels == 2
    else:
        with pytest.raises(ValueError, match=expected_error):
            load_pipeline(s1_path, pot_path, sw_path)


def test_predict_cli_schema_and_overlay(tmp_path: Path, monkeypatch, capsys) -> None:
    s1_path, pot_path, sw_path = _save_tiny_pipeline_checkpoints(
        tmp_path, width=576, height=768, pot_extra={"slot_axis": False, "slit_tail": False}
    )
    photo = tmp_path / "board.jpg"
    Image.new("RGB", (600, 800), (220, 220, 210)).save(photo)
    out_json = tmp_path / "result.json"
    out_overlay = tmp_path / "overlay.jpg"
    rel_photo = "board.jpg"
    monkeypatch.chdir(tmp_path)

    cli_main([
        "predict",
        rel_photo,
        "--stage1-checkpoint", str(s1_path),
        "--pot-checkpoint", str(pot_path),
        "--switch-checkpoint", str(sw_path),
        "--output", str(out_json),
        "--overlay", str(out_overlay),
    ])
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert file_payload["schema_version"] == 2
    assert file_payload["image"] == rel_photo
    for key, ckpt in (("stage1", s1_path), ("dial", pot_path), ("switch", sw_path)):
        assert file_payload["models"][key]["file"] == ckpt.name
        assert file_payload["models"][key]["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert isinstance(file_payload["board_rotation_deg"], float)
    pot = file_payload["potentiometer"]
    assert pot["angle_deg"] is None or isinstance(pot["angle_deg"], float)
    assert pot["coordinate_space"] == "576x768 working image"
    assert len(pot["center_xy"]) == 2 and len(pot["tip_xy"]) == 2
    assert "angle_convention" in pot
    for side in ("left", "right"):
        assert isinstance(file_payload["switches"][side]["on"], bool)
        assert isinstance(file_payload["switches"][side]["probability_on"], float)
        assert 0.0 <= file_payload["switches"][side]["probability_on"] <= 1.0
    assert isinstance(file_payload["input_conditions"], str)

    rendered = cv2.imread(str(out_overlay))
    assert rendered is not None
    assert rendered.shape == (768, 576, 3)

    # Verify draw_pipeline_overlay does not mutate its input buffer.
    pipeline = load_pipeline(s1_path, pot_path, sw_path)
    working_rgb = Image.new("RGB", (576, 768), (200, 200, 200))
    tf = make_letterbox_transform(600, 800, 576, 768)
    pred = run_pipeline(pipeline, working_rgb, np.asarray(Image.open(photo)), tf)
    blank = np.zeros((768, 576, 3), dtype=np.uint8)
    ov = draw_pipeline_overlay(blank, pred)
    assert np.all(blank == 0)
    assert ov.shape == blank.shape and np.any(ov != 0)


def test_predict_photo_matches_separate_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "weights"
    weights.mkdir()
    names = ("stage1-locator.pt", "dial-crop.pt", "switch-crop.pt")
    for path, name in zip(_save_tiny_pipeline_checkpoints(weights), names, strict=True):
        path.rename(weights / name)
    Image.new("RGB", (600, 800), (220, 220, 210)).save("board.jpg")
    cli_main(["predict", "board.jpg", "--stage1-checkpoint", "weights/stage1-locator.pt",
              "--pot-checkpoint", "weights/dial-crop.pt", "--switch-checkpoint", "weights/switch-crop.pt",
              "--output", "controls.json"])
    expected_cnn = json.loads(capsys.readouterr().out)
    cli_main(["predict-tone", "controls.json", "--json", "-"])
    expected_tone = json.loads(capsys.readouterr().out)

    command = ["predict-photo", "board.jpg", "--weights-dir", "weights", "--output-dir", "results"]
    cli_main(command)
    assert expected_tone["summary"] in capsys.readouterr().out
    assert json.loads(Path("results/cnn.json").read_text()) == expected_cnn
    assert json.loads(Path("results/tone.json").read_text()) == expected_tone
    for name in ("overlay.jpg", "prediction.png"):
        with Image.open(Path("results") / name) as image:
            image.verify()
    with pytest.raises(SystemExit) as stopped:
        cli_main(command)
    assert stopped.value.code == 2
    assert "already exists" in capsys.readouterr().err
