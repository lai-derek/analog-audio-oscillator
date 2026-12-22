from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from oscillator_cv.annotation import annotate_interactive, import_scripted_annotations
from oscillator_cv.dataset import AnnotatedImageDataset, SyntheticOscillatorDataset
from oscillator_cv.imaging import letterbox_image, load_board_portrait_rgb
from oscillator_cv.manifest import capture_rows, validate_capture_plan, write_capture_plan
from oscillator_cv.model import ModelConfig, model_from_checkpoint
from oscillator_cv.preprocess import import_images, preprocess_check
from oscillator_cv.stage2 import (
    draw_pipeline_overlay,
    evaluate_two_stage,
    load_pipeline,
    run_pipeline,
    train_stage2_models,
)
from oscillator_cv.training import evaluate_model, load_checkpoint, train_model
from oscillator_cv import tone
from oscillator_cv.photo_report import render_photo_report


ANGLE_CONVENTION = (
    "dial center to orange tip; degrees counterclockwise from board +x "
    "(power module at top), board rotation removed; range [0, 360)"
)
INPUT_CONDITIONS = (
    "Whole board visible with a small margin, framed like the training photos; "
    "other framings are outside the trained range."
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path(value: str) -> Path:
    return Path(value).resolve()


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2))


def _dataset_from_args(args: argparse.Namespace, for_evaluation: bool = False):
    if args.synthetic:
        return SyntheticOscillatorDataset(
            samples=args.samples,
            width=args.image_width,
            height=args.image_height,
            seed=args.seed,
        )
    if not args.manifest or not args.annotations:
        raise ValueError("real-image operation requires --manifest and --annotations")
    split = args.split if getattr(args, "split", None) else ("test" if for_evaluation else "train")
    augment = bool(getattr(args, "augment", False)) and not for_evaluation
    return AnnotatedImageDataset(
        _path(args.manifest),
        _path(args.annotations),
        split=split,
        augment=augment,
        augment_seed=args.seed,
    )


def command_capture_plan(args: argparse.Namespace) -> None:
    rows = capture_rows()
    validate_capture_plan(rows)
    output = _path(args.output)
    write_capture_plan(output)
    _print_json(
        {
            "output": str(output),
            "images": len(rows),
            "sessions": 3,
            "potentiometer_targets_deg": list(range(45, 316, 30)),
            "switch_combinations": [[0, 0], [1, 0], [1, 1], [0, 1]],
        }
    )


def command_import_images(args: argparse.Namespace) -> None:
    result = import_images(
        _path(args.source_dir),
        _path(args.output_dir),
        _path(args.manifest),
        _path(args.capture_plan) if args.capture_plan else None,
        args.width,
        args.height,
    )
    _print_json(result)


def command_annotate(args: argparse.Namespace) -> None:
    if args.script:
        result = import_scripted_annotations(_path(args.manifest), _path(args.output), _path(args.script))
    else:
        result = annotate_interactive(_path(args.manifest), _path(args.output), review_pot=args.review_pot)
    _print_json(result)


def command_label_repeat(args: argparse.Namespace) -> None:
    from oscillator_cv.label_repeat import DEFAULT_S03_IMAGES, run_label_repeat

    image_ids = args.images.split(",") if args.images else list(DEFAULT_S03_IMAGES)
    _print_json(run_label_repeat(_path(args.manifest), _path(args.annotations), _path(args.output),
                                 image_ids, repeats=args.repeats, seed=args.seed))


def command_label_repeat_report(args: argparse.Namespace) -> None:
    from oscillator_cv.label_repeat import report_label_repeat

    summary = report_label_repeat(_path(args.session), _path(args.evaluation) if args.evaluation else None)
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _print_json(summary)


def command_preprocess_check(args: argparse.Namespace) -> None:
    result = preprocess_check(
        _path(args.manifest),
        _path(args.output_dir),
        _path(args.annotations) if args.annotations else None,
    )
    _print_json({"images": len(result["images"]), "output_dir": str(_path(args.output_dir))})


def command_train(args: argparse.Namespace) -> None:
    dataset = _dataset_from_args(args)
    sample_image, _, _ = dataset[0]
    config = ModelConfig(
        base_channels=args.base_channels,
        normalization=args.normalization,
        switch_pool_grid=args.switch_pool_grid,
        input_width=int(sample_image.shape[2]),
        input_height=int(sample_image.shape[1]),
    )
    checkpoint = train_model(
        dataset=dataset,
        output_dir=_path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        model_config=config,
        resume=_path(args.resume) if args.resume else None,
        device_name=args.device,
        training_source="synthetic-smoke-fixtures" if args.synthetic else "annotated-images",
        seed=args.seed,
    )
    _print_json({"checkpoint": str(checkpoint), "training_source": "synthetic" if args.synthetic else "annotated-images"})


def command_evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    checkpoint = load_checkpoint(_path(args.checkpoint), device)
    config = checkpoint["model_config"]
    if args.synthetic:
        args.image_width = config["input_width"]
        args.image_height = config["input_height"]
    dataset = _dataset_from_args(args, for_evaluation=True)
    model = model_from_checkpoint(checkpoint, device)
    metrics = evaluate_model(model, dataset, batch_size=args.batch_size)
    metrics["checkpoint"] = str(_path(args.checkpoint))
    metrics["checkpoint_training_source"] = checkpoint.get("training_source", "unknown")
    output = _path(args.output) if args.output else None
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    _print_json(metrics)


def _predict_image(image: str, device: str, stage1_path: Path, pot_path: Path, switch_path: Path):
    """Return the public CNN result and the intermediate data used for rendering."""
    pipeline = load_pipeline(stage1_path, pot_path, switch_path, device_name=device)
    config = pipeline.stage1.config
    original = load_board_portrait_rgb(_path(image))
    working, transform = letterbox_image(original, config.input_width, config.input_height)
    prediction = run_pipeline(pipeline, working, np.asarray(original), transform)
    pot_angle = prediction["pot_angle_deg"]
    result = {
        "schema_version": 2,
        "image": image,
        "models": {
            "stage1": {"file": stage1_path.name, "sha256": _sha256_file(stage1_path)},
            "dial": {"file": pot_path.name, "sha256": _sha256_file(pot_path)},
            "switch": {"file": switch_path.name, "sha256": _sha256_file(switch_path)},
        },
        "board_rotation_deg": round(prediction["board_rotation_deg"], 2),
        "potentiometer": {
            "angle_deg": round(pot_angle, 2) if pot_angle is not None else None,
            "angle_convention": ANGLE_CONVENTION,
            "center_xy": [round(v, 2) for v in prediction["pot_center_xy"]],
            "tip_xy": [round(v, 2) for v in prediction["pot_tip_xy"]],
            "coordinate_space": f"{config.input_width}x{config.input_height} working image",
        },
        "switches": {
            "left": {
                "on": bool(prediction["switch_states"][0]),
                "probability_on": round(prediction["switch_probs"][0], 4),
            },
            "right": {
                "on": bool(prediction["switch_states"][1]),
                "probability_on": round(prediction["switch_probs"][1], 4),
            },
        },
        "input_conditions": INPUT_CONDITIONS,
    }
    return result, working, prediction


def _write_overlay(working, prediction: dict[str, Any], overlay_path: Path) -> None:
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    working_bgr = cv2.cvtColor(np.asarray(working), cv2.COLOR_RGB2BGR)
    overlay = draw_pipeline_overlay(working_bgr, prediction)
    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"could not write overlay image: {overlay_path}")


def command_predict(args: argparse.Namespace) -> None:
    result, working, prediction = _predict_image(
        args.image, args.device, _path(args.stage1_checkpoint), _path(args.pot_checkpoint), _path(args.switch_checkpoint)
    )
    if args.overlay:
        _write_overlay(working, prediction, _path(args.overlay))
    if args.output:
        output = _path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _print_json(result)


def command_predict_photo(args: argparse.Namespace) -> None:
    weights = _path(args.weights_dir)
    checkpoints = [weights / name for name in ("stage1-locator.pt", "dial-crop.pt", "switch-crop.pt")]
    for path in checkpoints:
        if not path.is_file():
            raise ValueError(f"Missing {path}. Download the three cnn-v1 weights and set --weights-dir.")
    directory = _path(args.output_dir) if args.output_dir else None
    if directory and directory.exists():
        raise ValueError(f"Choose a new --output-dir. {directory} already exists.")

    result, working, prediction = _predict_image(args.image, args.device, *checkpoints)
    estimate = tone.estimate_from_result(args, result)
    if directory:
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
            folder = Path(staging)
            for name, data in (("cnn.json", result), ("tone.json", estimate)):
                (folder / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            _write_overlay(working, prediction, folder / "overlay.jpg")
            render_photo_report(working, prediction, estimate).save(folder / "prediction.png")
            folder.rename(directory)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(tone.format_text(estimate))
    if directory:
        print(f"Saved predictions and images in {directory}")


def command_train_stage2(args: argparse.Namespace) -> None:
    summary = train_stage2_models(
        manifest_path=_path(args.manifest),
        annotations_path=_path(args.annotations),
        output_dir=_path(args.output_dir),
        split=args.split,
        pot_epochs=args.pot_epochs,
        switch_epochs=args.switch_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device_name=args.device,
        rotation_deg=args.rotation_deg,
        pot_only=args.pot_only,
    )
    _print_json(summary)


def command_evaluate_stage2(args: argparse.Namespace) -> None:
    metrics = evaluate_two_stage(
        stage1_checkpoint_path=_path(args.stage1_checkpoint),
        pot_checkpoint_path=_path(args.pot_checkpoint),
        switch_checkpoint_path=_path(args.switch_checkpoint),
        manifest_path=_path(args.manifest),
        annotations_path=_path(args.annotations),
        split=args.split,
        device_name=args.device,
        output_dir=_path(args.output_dir) if args.output_dir else None,
    )
    compact = {k: v for k, v in metrics.items() if k != "per_image"}
    _print_json(compact)


def _add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest")
    parser.add_argument("--annotations")
    parser.add_argument("--split")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--image-width", type=int, default=96)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--seed", type=int, default=11, help="training RNG and synthetic fixture seed (default: 11)")


def command_predict_tone(args: argparse.Namespace) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tone.run(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oscillator-cv")
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture = subparsers.add_parser("capture-plan", help="generate the three-session pilot capture plan")
    capture.add_argument("--output", default="data/manifests/pilot-capture-plan.csv")
    capture.set_defaults(function=command_capture_plan)

    image_import = subparsers.add_parser("import-images", help="normalize JPEG orientation and build a dataset manifest")
    image_import.add_argument("source_dir")
    image_import.add_argument("--output-dir", required=True)
    image_import.add_argument("--manifest", required=True)
    image_import.add_argument("--capture-plan")
    image_import.add_argument("--width", type=int, default=576)
    image_import.add_argument("--height", type=int, default=768)
    image_import.set_defaults(function=command_import_images)

    annotate = subparsers.add_parser("annotate", help="annotate board axis, potentiometer points, and switch states")
    annotate.add_argument("manifest")
    annotate.add_argument("--output", required=True)
    annotation_mode = annotate.add_mutually_exclusive_group()
    annotation_mode.add_argument("--script", help="noninteractive JSON annotations for reproducible tests or reviewed imports")
    annotation_mode.add_argument("--review-pot", action="store_true", help="refine saved center/tip labels in original-resolution zoom, retaining axis/switches")
    annotate.set_defaults(function=command_annotate)

    repeat = subparsers.add_parser("label-repeat", help="label the same dial photos several times to measure click spread")
    repeat.add_argument("manifest")
    repeat.add_argument("--annotations", required=True, help="saved labels; the board axis and zoom center come from here")
    repeat.add_argument("--output", required=True, help="session file; rerun with the same arguments to resume")
    repeat.add_argument("--images", help="comma-separated image ids (default: 10 chosen s03 photos)")
    repeat.add_argument("--repeats", type=int, default=3)
    repeat.add_argument("--seed", type=int, default=7)
    repeat.set_defaults(function=command_label_repeat)

    repeat_report = subparsers.add_parser("label-repeat-report", help="summarize a label-repeat session")
    repeat_report.add_argument("session")
    repeat_report.add_argument("--evaluation", help="evaluate-stage2 evaluation.json to compare model error with label spread")
    repeat_report.add_argument("--output")
    repeat_report.set_defaults(function=command_label_repeat_report)

    check = subparsers.add_parser("preprocess-check", help="render normalized images and annotation overlays")
    check.add_argument("manifest")
    check.add_argument("--annotations")
    check.add_argument("--output-dir", required=True)
    check.set_defaults(function=command_preprocess_check)

    train = subparsers.add_parser("train", help="train or resume the custom multitask CNN")
    _add_dataset_arguments(train)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--resume")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--base-channels", type=int, default=16)
    train.add_argument("--normalization", choices=("group", "batch"), default="group")
    train.add_argument("--switch-pool-grid", type=int, default=4)
    train.add_argument("--augment", action="store_true", help="apply geometric and lighting augmentation to annotated training images")
    train.add_argument("--device", default="cpu")
    train.set_defaults(function=command_train)

    evaluate = subparsers.add_parser("evaluate", help="evaluate orientation, switches, and potentiometer keypoints/angle")
    evaluate.add_argument("checkpoint")
    _add_dataset_arguments(evaluate)
    evaluate.add_argument("--batch-size", type=int, default=4)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--output")
    evaluate.set_defaults(function=command_evaluate)

    predict = subparsers.add_parser("predict", help="run the two-stage pipeline on one image and emit structured JSON")
    predict.add_argument("image")
    predict.add_argument("--stage1-checkpoint", required=True)
    predict.add_argument("--pot-checkpoint", required=True)
    predict.add_argument("--switch-checkpoint", required=True)
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--output")
    predict.add_argument("--overlay")
    predict.set_defaults(function=command_predict)

    photo = subparsers.add_parser("predict-photo", help="read the controls and estimate frequency from a photo")
    photo.add_argument("image")
    photo.add_argument("--weights-dir", default=".", help="folder containing the three cnn-v1 checkpoints")
    photo.add_argument("--device", default="cpu")
    photo.add_argument("--output-dir", help="save predictions, overlay and visual report in a new folder")
    tone.add_model_arguments(photo)
    photo.set_defaults(function=command_predict_photo)

    train_s2 = subparsers.add_parser("train-stage2", help="train full-resolution Stage-2 pot and switch crop CNNs")
    train_s2.add_argument("--manifest", required=True)
    train_s2.add_argument("--annotations", required=True)
    train_s2.add_argument("--split", default="train")
    train_s2.add_argument("--output-dir", required=True)
    train_s2.add_argument("--pot-epochs", type=int, default=80)
    train_s2.add_argument("--switch-epochs", type=int, default=80)
    train_s2.add_argument("--batch-size", type=int, default=8)
    train_s2.add_argument("--learning-rate", type=float, default=1e-3)
    train_s2.add_argument("--seed", type=int, default=11)
    train_s2.add_argument("--device", default="cpu")
    train_s2.add_argument("--pot-only", action="store_true", help="train only the dial crop model")
    train_s2.add_argument("--rotation-deg", type=float, default=8.0,
                          help="dial crop rotation augmentation range, +/- degrees (180 = any angle)")
    train_s2.set_defaults(function=command_train_stage2)

    eval_s2 = subparsers.add_parser("evaluate-stage2", help="evaluate full Stage-1 -> Stage-2 pipeline")
    eval_s2.add_argument("--stage1-checkpoint", required=True)
    eval_s2.add_argument("--pot-checkpoint", required=True)
    eval_s2.add_argument("--switch-checkpoint", required=True)
    eval_s2.add_argument("--manifest", required=True)
    eval_s2.add_argument("--annotations", required=True)
    eval_s2.add_argument("--split", default="validation")
    eval_s2.add_argument("--device", default="cpu")
    eval_s2.add_argument("--output-dir")
    eval_s2.set_defaults(function=command_evaluate_stage2)

    predict_tone = subparsers.add_parser(
        "predict-tone", help="predict the oscillator frequency range from one predict result JSON"
    )
    tone.add_arguments(predict_tone)
    predict_tone.set_defaults(function=command_predict_tone)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except (ValueError, OSError, FileExistsError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
