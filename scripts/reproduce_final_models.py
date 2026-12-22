"""Retrain the three final oscillator CNN checkpoints and evaluate on s03.

Expected dataset layout:
  <dataset_root>/s01/manifest.json, s01/labels.json
  <dataset_root>/s02/manifest.json, s02/labels.json
  <dataset_root>/s03/manifest.json, s03/labels.json

Paths inside each manifest may be relative to that manifest's directory.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from oscillator_cv.cli import main as cli_main
from oscillator_cv.manifest import (
    read_annotations,
    read_dataset_manifest,
    write_annotations,
    write_dataset_manifest,
)

TRAIN_SESSIONS = ("s01", "s02")
TEST_SESSION = "s03"
POINT_KEYS = ("axis_head", "axis_tail", "pot_center", "pot_tip")


def _load_and_validate_session(dataset_root: Path, session: str) -> tuple[Path, Path, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    manifest_path = dataset_root / session / "manifest.json"
    labels_path = dataset_root / session / "labels.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing session manifest: {manifest_path}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"missing session labels: {labels_path}")

    rows = read_dataset_manifest(manifest_path)["images"]
    labels = read_annotations(labels_path)
    if not rows:
        raise ValueError(f"{session}: manifest contains no images")
    row_ids = {row["image_id"] for row in rows}
    if set(labels) != row_ids:
        raise ValueError(f"{session}: labels image IDs do not match manifest image IDs")

    for row in rows:
        image_id = row["image_id"]
        label = labels[image_id]
        if label["status"] != "valid":
            raise ValueError(f"{session}/{image_id}: expected valid annotation status, got {label['status']}")
        if session == TEST_SESSION and row.get("split") != "test":
            raise ValueError(f"{session}/{image_id}: expected split='test', got {row.get('split')!r}")
        for path_key in ("source_path", "working_path"):
            if not Path(row[path_key]).is_file():
                raise FileNotFoundError(f"{session}/{image_id}: missing {path_key}: {row[path_key]}")
        for switch_key in ("s_left_on", "s_right_on"):
            if switch_key in row and row[switch_key] != label[switch_key]:
                raise ValueError(f"{session}/{image_id}: {switch_key} mismatch between manifest and labels")
        for key in POINT_KEYS:
            x, y = label[key]
            if not (0 <= x < row["working_width"] and 0 <= y < row["working_height"]):
                raise ValueError(f"{session}/{image_id}: {key} out of bounds: {(x, y)}")
        if math.dist(label["pot_center"], label["pot_tip"]) <= 0.0:
            raise ValueError(f"{session}/{image_id}: pot_center equals pot_tip")
        if math.dist(label["axis_head"], label["axis_tail"]) <= 0.0:
            raise ValueError(f"{session}/{image_id}: axis_head equals axis_tail")

    return manifest_path, labels_path, rows, labels


def combine_training_sessions(dataset_root: Path, output_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Validate s01/s02/s03 and write combined s01+s02 training files into output_dir."""
    train_rows: list[dict[str, Any]] = []
    train_labels: dict[str, dict[str, Any]] = {}
    for session in TRAIN_SESSIONS:
        _, _, rows, labels = _load_and_validate_session(dataset_root, session)
        for row in rows:
            image_id = row["image_id"]
            if image_id in train_labels:
                raise ValueError(f"duplicate image_id across training sessions: {image_id}")
            train_rows.append({**row, "split": "train"})
        train_labels.update(labels)

    s03_manifest, s03_labels, _, _ = _load_and_validate_session(dataset_root, TEST_SESSION)

    train_manifest = output_dir / "train-manifest.json"
    train_annotations = output_dir / "train-annotations.json"
    write_dataset_manifest(train_manifest, train_rows)
    write_annotations(train_annotations, train_labels)
    return train_manifest, train_annotations, s03_manifest, s03_labels


def reproduce_final_models(
    dataset_root: Path,
    output_dir: Path,
    *,
    stage1_epochs: int = 40,
    stage1_refine_epochs: int = 20,
    pot_epochs: int = 80,
    switch_epochs: int = 120,
) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")
    if min(stage1_epochs, stage1_refine_epochs, pot_epochs, switch_epochs) < 1:
        raise ValueError("all epoch counts must be positive")

    train_manifest, train_annotations, s03_manifest, s03_labels = combine_training_sessions(
        dataset_root, output_dir
    )
    data_args = [
        "--manifest", str(train_manifest),
        "--annotations", str(train_annotations),
        "--split", "train",
        "--seed", "11",
    ]
    stage1_dir = output_dir / "stage1"
    refine_dir = output_dir / "stage1-refine"
    stage2_dir = output_dir / "stage2"
    eval_dir = output_dir / "s03-eval"

    stage1_initial = stage1_dir / f"checkpoint-epoch-{stage1_epochs:04d}.pt"
    stage1_final = refine_dir / f"checkpoint-epoch-{stage1_epochs + stage1_refine_epochs:04d}.pt"
    pot_final = stage2_dir / "pot-crop-final.pt"
    switch_final = stage2_dir / "switch-crop-final.pt"

    print(f"Stage 1: {stage1_epochs} epochs at lr=0.001", flush=True)
    cli_main([
        "train", *data_args, "--augment", "--epochs", str(stage1_epochs),
        "--batch-size", "4", "--learning-rate", "0.001", "--output-dir", str(stage1_dir),
    ])
    print(f"Stage 1 refine: {stage1_refine_epochs} epochs at lr=0.0003", flush=True)
    cli_main([
        "train", *data_args, "--augment", "--epochs", str(stage1_refine_epochs),
        "--batch-size", "4", "--learning-rate", "0.0003", "--output-dir", str(refine_dir),
        "--resume", str(stage1_initial),
    ])
    print(f"Stage 2: {pot_epochs} dial epochs (rot180) and {switch_epochs} switch epochs", flush=True)
    cli_main([
        "train-stage2", *data_args, "--pot-epochs", str(pot_epochs), "--rotation-deg", "180",
        "--switch-epochs", str(switch_epochs), "--batch-size", "8", "--learning-rate", "0.001",
        "--output-dir", str(stage2_dir),
    ])
    print("Evaluating final pipeline on s03 (split=test)", flush=True)
    cli_main([
        "evaluate-stage2",
        "--stage1-checkpoint", str(stage1_final),
        "--pot-checkpoint", str(pot_final),
        "--switch-checkpoint", str(switch_final),
        "--manifest", str(s03_manifest),
        "--annotations", str(s03_labels),
        "--split", "test",
        "--output-dir", str(eval_dir),
    ])
    return {
        "stage1_checkpoint": stage1_final,
        "pot_checkpoint": pot_final,
        "switch_checkpoint": switch_final,
        "evaluation": eval_dir / "evaluation.json",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce the three final oscillator CNN checkpoints and s03 evaluation.")
    parser.add_argument("--dataset-root", required=True, help="folder containing s01/, s02/, and s03/ subdirectories")
    parser.add_argument("--output-dir", required=True, help="new output directory (must not already exist)")
    parser.add_argument("--epochs-override", type=int, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    epochs = args.epochs_override
    if epochs is not None:
        reproduce_final_models(
            Path(args.dataset_root).resolve(),
            Path(args.output_dir).resolve(),
            stage1_epochs=epochs,
            stage1_refine_epochs=epochs,
            pot_epochs=epochs,
            switch_epochs=epochs,
        )
        return
    reproduce_final_models(
        Path(args.dataset_root).resolve(),
        Path(args.output_dir).resolve(),
    )


if __name__ == "__main__":
    main()
