"""Label repeatability test: label the same dial photos several times and measure the spread.

The orange tip is one end of the screwdriver slit, so each trial asks for three clicks:
the dial center, the orange tip, and the far end of the slit. The board axis comes from
the saved label, so the measured spread covers only these dial clicks. Earlier labels are never shown, the
trials are shuffled so repeats of one photo are not back to back, and the zoom window is
shifted a little on every trial so the dial does not sit at the same screen position.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from oscillator_cv.geometry import (
    LetterboxTransform,
    board_rotation_degrees,
    circular_error_degrees,
    potentiometer_angle_degrees,
    wrap_degrees,
    wrap_degrees_360,
)
from oscillator_cv.manifest import read_annotations, read_dataset_manifest

FORMAT_VERSION = 1
LABEL_KEYS = ("pot_center", "pot_tip", "pot_slit_tail")
PROMPTS = (
    "Click dial CENTER",
    "Click orange arrow TIP",
    "Click the OTHER end of the slit (opposite the tip)",
)
ZOOM_JITTER_PX = 6.0

# s03 photos where R10 missed by 15-26 degrees, plus three that it got within 3 degrees.
DEFAULT_S03_IMAGES = (
    "s03_p09_l0_r0_117", "s03_p09_l1_r0_118", "s03_p09_l0_r1_120", "s03_p09_l1_r1_119",
    "s03_p07_l1_r1_111", "s03_p07_l0_r1_112", "s03_p04_l1_r0_098",
    "s03_p00_l1_r0_082", "s03_p06_l1_r0_106", "s03_p08_l1_r0_114",
)


def build_trials(image_ids: list[str], repeats: int, seed: int) -> list[dict[str, Any]]:
    """Shuffle repeats so the same photo never appears twice in a row."""
    if repeats < 2:
        raise ValueError("a repeatability test needs at least 2 repeats")
    if len(set(image_ids)) != len(image_ids) or not image_ids:
        raise ValueError("image ids must be unique and non-empty")
    rng = random.Random(seed)
    order: list[str] = []
    for _ in range(repeats):
        block = list(image_ids)
        rng.shuffle(block)
        # Swap the block's first item if it would repeat the previous block's last photo.
        if order and len(block) > 1 and block[0] == order[-1]:
            block[0], block[1] = block[1], block[0]
        order.extend(block)
    counts: dict[str, int] = {}
    trials = []
    for index, image_id in enumerate(order):
        counts[image_id] = counts.get(image_id, 0) + 1
        jitter = (rng.uniform(-ZOOM_JITTER_PX, ZOOM_JITTER_PX), rng.uniform(-ZOOM_JITTER_PX, ZOOM_JITTER_PX))
        trials.append({"trial": index, "image_id": image_id, "repeat": counts[image_id], "zoom_jitter": list(jitter)})
    return trials


def _new_session(manifest_path: Path, annotations_path: Path, image_ids: list[str], repeats: int, seed: int) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "manifest": str(manifest_path),
        "annotations": str(annotations_path),
        "image_ids": list(image_ids),
        "repeats": repeats,
        "seed": seed,
        "trials": build_trials(list(image_ids), repeats, seed),
        "labels": [],
    }


def load_or_create_session(
    output_path: Path, manifest_path: Path, annotations_path: Path, image_ids: list[str], repeats: int, seed: int,
) -> dict[str, Any]:
    if output_path.exists():
        session = json.loads(output_path.read_text(encoding="utf-8"))
        same = (session.get("image_ids") == list(image_ids) and session.get("repeats") == repeats
                and session.get("seed") == seed)
        if not same:
            raise ValueError(f"{output_path} holds a different test; pick another --output to start a new one")
        return session
    return _new_session(manifest_path, annotations_path, image_ids, repeats, seed)


def _save(path: Path, session: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")


def run_label_repeat(
    manifest_path: Path, annotations_path: Path, output_path: Path,
    image_ids: list[str], repeats: int = 3, seed: int = 7,
) -> dict[str, Any]:
    """Interactive OpenCV session. Resumes where it stopped if the output file exists."""
    import cv2
    import numpy as np

    from oscillator_cv.annotation_zoom import PotZoomView
    from oscillator_cv.imaging import load_board_portrait_rgb

    records = {r["image_id"]: r for r in read_dataset_manifest(manifest_path)["images"]}
    annotations = read_annotations(annotations_path)
    for image_id in image_ids:
        if image_id not in records or annotations.get(image_id, {}).get("status") != "valid":
            raise ValueError(f"{image_id} needs a manifest record and a valid saved label")
    session = load_or_create_session(output_path, manifest_path, annotations_path, image_ids, repeats, seed)
    done = {label["trial"] for label in session["labels"]}
    window = "oscillator-cv label repeat"
    written = 0
    try:
        for trial in session["trials"]:
            if trial["trial"] in done:
                continue
            record, saved = records[trial["image_id"]], annotations[trial["image_id"]]
            transform = LetterboxTransform(**record["transform"])
            center = (saved["pot_center"][0] + trial["zoom_jitter"][0], saved["pot_center"][1] + trial["zoom_jitter"][1])
            zoom = PotZoomView.create(load_board_portrait_rgb(Path(record["source_path"])), transform, center)
            base = cv2.cvtColor(np.asarray(zoom.image), cv2.COLOR_RGB2BGR)
            points: list[tuple[float, float]] = []

            def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
                if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(LABEL_KEYS) and y >= 84:
                    point = zoom.display_to_working_point((float(x), float(y)))
                    if point is not None:
                        points.append(point)

            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(window, base.shape[1], base.shape[0])
            cv2.setMouseCallback(window, on_mouse)
            while True:
                display = base.copy()
                for index, point in enumerate(points):
                    px, py = (round(v) for v in zoom.working_to_display_point(point))
                    cv2.drawMarker(display, (px, py), (0, 255, 255), cv2.MARKER_CROSS, 11, 1)
                    cv2.putText(display, str(index + 1), (px + 7, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                instruction = PROMPTS[len(points)] if len(points) < len(LABEL_KEYS) else "n saves and advances"
                lines = (f"trial {trial['trial'] + 1}/{len(session['trials'])}", instruction,
                         "u undo | z reset | x can't tell (skip) | q quit")
                cv2.rectangle(display, (0, 0), (display.shape[1] - 1, 83), (20, 20, 20), -1)
                for row, line in enumerate(lines):
                    cv2.putText(display, line, (8, 19 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
                cv2.imshow(window, display)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return {"labels_written": written, "output": str(output_path), "quit_early": True}
                if key == ord("u") and points:
                    points.pop()
                elif key == ord("z"):
                    points.clear()
                elif key == ord("x") or (key == ord("n") and len(points) == len(LABEL_KEYS)):
                    label: dict[str, Any] = {"trial": trial["trial"], "image_id": trial["image_id"], "repeat": trial["repeat"]}
                    if key == ord("x"):
                        label["skipped"] = True
                    else:
                        label.update({name: list(point) for name, point in zip(LABEL_KEYS, points)})
                    session["labels"].append(label)
                    _save(output_path, session)
                    written += 1
                    break
    finally:
        cv2.destroyAllWindows()
    return {"labels_written": written, "output": str(output_path), "quit_early": False}


# --- analysis -------------------------------------------------------------------------

def circular_mean_degrees(angles: list[float]) -> float:
    s = sum(math.sin(math.radians(a)) for a in angles)
    c = sum(math.cos(math.radians(a)) for a in angles)
    return wrap_degrees_360(math.degrees(math.atan2(s, c)))


def _spread(angles: list[float]) -> dict[str, float]:
    mean = circular_mean_degrees(angles)
    deviations = [wrap_degrees(a - mean) for a in angles]
    return {
        "mean_deg": round(mean, 2),
        "rms_dev_deg": round(math.sqrt(sum(d * d for d in deviations) / len(deviations)), 2),
        "range_deg": round(max(deviations) - min(deviations), 2),
    }


def _rms_px(points: list[tuple[float, float]]) -> float:
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    return math.sqrt(sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in points) / len(points))


def summarize_repeatability(
    session: dict[str, Any], annotations: dict[str, dict[str, Any]],
    evaluation: dict[str, Any] | None = None, scale: float | None = None,
) -> dict[str, Any]:
    """Per-photo click spread and angle spread, compared with the model error if given.

    `tip_angle` is the center-to-tip angle used for scoring. `slit_angle` runs from the
    far slit end to the tip, which is the full-length slit axis pointing the same way.
    Pixel values are working-image pixels; `scale` (working/original) adds original pixels.
    """
    predictions = {row["image_id"]: row for row in (evaluation or {}).get("per_image", [])}
    per_image: list[dict[str, Any]] = []
    pooled_tip: list[float] = []
    pooled_slit: list[float] = []
    for image_id in session["image_ids"]:
        labels = [lab for lab in session["labels"] if lab["image_id"] == image_id and not lab.get("skipped")]
        saved = annotations[image_id]
        rotation = board_rotation_degrees(tuple(saved["axis_tail"]), tuple(saved["axis_head"]))
        row: dict[str, Any] = {"image_id": image_id, "labels": len(labels),
                               "skipped": sum(1 for lab in session["labels"] if lab["image_id"] == image_id and lab.get("skipped"))}
        saved_tip_angle = potentiometer_angle_degrees(tuple(saved["pot_center"]), tuple(saved["pot_tip"]), rotation)
        row["saved_label_tip_angle_deg"] = round(saved_tip_angle, 2)
        if len(labels) >= 2:
            tip_angles = [potentiometer_angle_degrees(tuple(l["pot_center"]), tuple(l["pot_tip"]), rotation) for l in labels]
            slit_angles = [potentiometer_angle_degrees(tuple(l["pot_slit_tail"]), tuple(l["pot_tip"]), rotation)
                           for l in labels]
            tip, slit = _spread(tip_angles), _spread(slit_angles)
            row["tip_angle"], row["slit_angle"] = tip, slit
            pooled_tip.extend(wrap_degrees(a - tip["mean_deg"]) for a in tip_angles)
            pooled_slit.extend(wrap_degrees(a - slit["mean_deg"]) for a in slit_angles)
            # A nonzero mean offset means the clicked center sits off the slit line.
            row["slit_minus_tip_deg"] = round(wrap_degrees(slit["mean_deg"] - tip["mean_deg"]), 2)
            row["saved_label_minus_repeat_mean_deg"] = round(wrap_degrees(saved_tip_angle - tip["mean_deg"]), 2)
            for key in LABEL_KEYS:
                rms = _rms_px([tuple(l[key]) for l in labels])
                row[f"{key}_rms_px"] = round(rms, 2)
                if scale:
                    row[f"{key}_rms_original_px"] = round(rms / scale, 1)
            prediction = predictions.get(image_id)
            if prediction and prediction.get("pred_pot_deg") is not None:
                row["model_pred_deg"] = prediction["pred_pot_deg"]
                row["model_error_vs_saved_label_deg"] = round(circular_error_degrees(prediction["pred_pot_deg"], saved_tip_angle), 2)
                row["model_error_vs_repeat_mean_deg"] = round(circular_error_degrees(prediction["pred_pot_deg"], tip["mean_deg"]), 2)
                row["model_error_in_label_sigmas"] = (
                    round(row["model_error_vs_repeat_mean_deg"] / tip["rms_dev_deg"], 1) if tip["rms_dev_deg"] > 0 else None)
        per_image.append(row)

    def pooled(values: list[float]) -> float | None:
        return round(math.sqrt(sum(v * v for v in values) / len(values)), 2) if values else None

    summary: dict[str, Any] = {
        "photos": len(per_image),
        "labels": sum(r["labels"] for r in per_image),
        "pooled_tip_angle_rms_dev_deg": pooled(pooled_tip),
        "pooled_slit_angle_rms_dev_deg": pooled(pooled_slit),
        "per_image": per_image,
    }
    scored = [r for r in per_image if "model_error_vs_repeat_mean_deg" in r]
    if scored and summary["pooled_tip_angle_rms_dev_deg"]:
        sigma = summary["pooled_tip_angle_rms_dev_deg"]
        # One saved label is a single click set, so its own error is about one sigma.
        # Model misses beyond ~3 sigma are not explained by labeling noise.
        summary["label_noise_3sigma_deg"] = round(3 * sigma, 2)
        summary["model_misses_beyond_3sigma"] = [r["image_id"] for r in scored if r["model_error_vs_repeat_mean_deg"] > 3 * sigma]
        summary["model_errors_within_3sigma"] = [r["image_id"] for r in scored if r["model_error_vs_repeat_mean_deg"] <= 3 * sigma]
    return summary


def report_label_repeat(session_path: Path, evaluation_path: Path | None = None) -> dict[str, Any]:
    session = json.loads(session_path.read_text(encoding="utf-8"))
    # Published sessions store paths relative to the session file, not the caller's cwd.
    base = session_path.resolve().parent
    annotations = read_annotations(base / session["annotations"])
    records = {r["image_id"]: r for r in read_dataset_manifest(base / session["manifest"])["images"]}
    scales = {records[i]["transform"]["scale"] for i in session["image_ids"] if i in records}
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8")) if evaluation_path else None
    return summarize_repeatability(session, annotations, evaluation, scale=scales.pop() if len(scales) == 1 else None)
