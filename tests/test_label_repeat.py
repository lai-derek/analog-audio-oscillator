import json

import pytest
from PIL import Image

from oscillator_cv.geometry import make_letterbox_transform
from oscillator_cv.label_repeat import (
    build_trials,
    circular_mean_degrees,
    load_or_create_session,
    summarize_repeatability,
)


def test_trials_repeat_each_photo_and_never_back_to_back() -> None:
    ids = ["a", "b", "c", "d"]
    for seed in range(50):
        trials = build_trials(ids, repeats=3, seed=seed)
        order = [t["image_id"] for t in trials]
        assert sorted(order) == sorted(ids * 3)
        assert all(x != y for x, y in zip(order, order[1:]))
        assert all(abs(j) <= 6.0 for t in trials for j in t["zoom_jitter"])
    assert build_trials(ids, 3, 1) == build_trials(ids, 3, 1)


def test_circular_mean_handles_wraparound() -> None:
    from oscillator_cv.geometry import wrap_degrees
    assert wrap_degrees(circular_mean_degrees([358.0, 2.0])) == pytest.approx(0.0, abs=1e-9)
    assert circular_mean_degrees([350.0, 10.0, 20.0]) == pytest.approx(6.67, abs=0.05)


def _saved(center, tip):
    # Upright board: axis from buzzer (bottom) to power module (top) gives rotation 0.
    return {"status": "valid", "axis_tail": [100, 600], "axis_head": [100, 100],
            "pot_center": list(center), "pot_tip": list(tip)}


def test_summary_measures_spread_and_compares_model_error() -> None:
    # Tip at 0 deg (right of center), clicked at +2 and -2 degrees of a 20 px radius.
    import math
    from oscillator_cv.geometry import wrap_degrees
    def tip_at(deg):
        return [200 + 20 * math.cos(math.radians(deg)), 300 - 20 * math.sin(math.radians(deg))]
    labels = []
    for trial, deg in enumerate((2.0, -2.0, 0.0)):
        labels.append({"trial": trial, "image_id": "p", "repeat": trial + 1, "pot_center": [200, 300],
                       "pot_tip": tip_at(deg), "pot_slit_tail": [180, 300]})
    labels.append({"trial": 3, "image_id": "p", "repeat": 4, "skipped": True})
    session = {"image_ids": ["p"], "labels": labels}
    evaluation = {"per_image": [{"image_id": "p", "pred_pot_deg": 20.0}]}
    summary = summarize_repeatability(session, {"p": _saved((200, 300), tip_at(1.0))}, evaluation, scale=0.5)
    row = summary["per_image"][0]
    assert row["labels"] == 3 and row["skipped"] == 1
    assert row["tip_angle"]["mean_deg"] == pytest.approx(0.0, abs=1e-6)
    assert row["tip_angle"]["range_deg"] == pytest.approx(4.0, abs=1e-6)
    assert row["tip_angle"]["rms_dev_deg"] == pytest.approx(math.sqrt(8 / 3), abs=0.01)
    # The slit runs from its far end (left of center) to the tip, facing +x like the tip.
    assert abs(wrap_degrees(row["slit_angle"]["mean_deg"])) < 1e-6
    assert abs(row["slit_minus_tip_deg"]) < 0.5
    assert row["pot_slit_tail_rms_px"] == 0.0
    assert row["saved_label_minus_repeat_mean_deg"] == pytest.approx(1.0, abs=0.01)
    assert row["pot_center_rms_px"] == 0.0
    assert row["model_error_vs_repeat_mean_deg"] == pytest.approx(20.0, abs=0.01)
    assert summary["model_misses_beyond_3sigma"] == ["p"]


def test_resume_refuses_a_different_test(tmp_path) -> None:
    out = tmp_path / "session.json"
    session = load_or_create_session(out, tmp_path / "m.json", tmp_path / "a.json", ["a", "b"], 3, 7)
    out.write_text(json.dumps(session))
    assert load_or_create_session(out, tmp_path / "m.json", tmp_path / "a.json", ["a", "b"], 3, 7) == session
    with pytest.raises(ValueError, match="different test"):
        load_or_create_session(out, tmp_path / "m.json", tmp_path / "a.json", ["a", "b"], 4, 7)


def test_interactive_session_saves_hidden_repeats_and_resumes(monkeypatch, tmp_path) -> None:
    import cv2
    import oscillator_cv.label_repeat as module
    import oscillator_cv.imaging as imaging

    transform = make_letterbox_transform(1200, 1600)
    records = [{"image_id": i, "source_path": "x.jpg", "transform": transform.to_dict()} for i in ("a", "b")]
    saved = {i: _saved((280, 300), (285, 310)) for i in ("a", "b")}
    monkeypatch.setattr(module, "read_dataset_manifest", lambda _: {"images": records})
    monkeypatch.setattr(module, "read_annotations", lambda _: saved)
    monkeypatch.setattr(imaging, "load_board_portrait_rgb", lambda _: Image.new("RGB", (1200, 1600)))
    callbacks = {}
    for name in ("namedWindow", "resizeWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *_: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _, cb: callbacks.update(mouse=cb))
    keys = iter([ord("n")] * 2 + [ord("q")])

    def click_three_then_key(_):
        for x, y in ((288, 384), (300, 380), (270, 390)):
            callbacks["mouse"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        return next(keys)

    monkeypatch.setattr(cv2, "waitKey", click_three_then_key)
    out = tmp_path / "repeat.json"
    first = module.run_label_repeat(tmp_path / "m.json", tmp_path / "a.json", out, ["a", "b"], repeats=2, seed=3)
    assert first == {"labels_written": 2, "output": str(out), "quit_early": True}
    session = json.loads(out.read_text())
    assert [lab["trial"] for lab in session["labels"]] == [0, 1]
    assert all(len(lab["pot_slit_tail"]) == 2 and "pot_slot_outer" not in lab for lab in session["labels"])
    keys = iter([ord("n")] * 2)
    second = module.run_label_repeat(tmp_path / "m.json", tmp_path / "a.json", out, ["a", "b"], repeats=2, seed=3)
    assert second["labels_written"] == 2 and not second["quit_early"]
    assert [lab["trial"] for lab in json.loads(out.read_text())["labels"]] == [0, 1, 2, 3]
