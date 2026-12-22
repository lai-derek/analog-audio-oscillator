from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from oscillator_cv.dataset import gaussian_heatmap
from oscillator_cv.geometry import (
    LetterboxTransform,
    board_rotation_degrees,
    circular_error_degrees,
    potentiometer_angle_degrees,
)
from oscillator_cv.imaging import load_board_portrait_rgb, pil_to_tensor_array
from oscillator_cv.manifest import read_annotations, read_dataset_manifest
from oscillator_cv.model import ConvBlock, MultiTaskCNN, model_from_checkpoint
from oscillator_cv.training import (
    decode_batch,
    heatmap_argmax_points,
    load_checkpoint,
    spatial_heatmap_loss,
)

POT_CROP_HALF_PX = 36.0
POT_CROP_SIZE = 128
SWITCH_CROP_HALF_PX = 34.0
SWITCH_CROP_SIZE = 96
LEFT_SWITCH_OFFSET = (-47.0, 90.0)
RIGHT_SWITCH_OFFSET = (4.0, 90.0)


@dataclass(frozen=True)
class CropWindow:
    """Square crop in full-resolution portrait space mapped to a fixed CNN patch."""

    orig_x0: float
    orig_y0: float
    orig_size: float
    out_size: int
    working_transform: LetterboxTransform

    def working_to_crop(self, point: tuple[float, float]) -> tuple[float, float]:
        ox, oy = self.working_transform.inverse_point(point)
        scale = self.out_size / self.orig_size
        return ((ox - self.orig_x0) * scale, (oy - self.orig_y0) * scale)

    def crop_to_working(self, point: tuple[float, float]) -> tuple[float, float]:
        scale = self.orig_size / self.out_size
        ox = self.orig_x0 + point[0] * scale
        oy = self.orig_y0 + point[1] * scale
        return self.working_transform.forward_point((ox, oy))


@dataclass(frozen=True)
class OscillatorPipeline:
    """Loaded Stage-1 and Stage-2 models ready for per-image inference."""

    stage1: MultiTaskCNN
    pot: PotCropCNN
    switch: SwitchCropCNN
    device: torch.device


def rotate_board_offset(offset: tuple[float, float], board_rotation_deg: float) -> tuple[float, float]:
    """Rotate a nominal upright board offset by the board tilt angle (CCW in image space)."""
    rad = math.radians(-board_rotation_deg)
    ox, oy = offset
    return (ox * math.cos(rad) - oy * math.sin(rad), ox * math.sin(rad) + oy * math.cos(rad))


def extract_fullres_crop(
    original_rgb: np.ndarray,
    working_transform: LetterboxTransform,
    working_center: tuple[float, float],
    half_working_px: float,
    out_size: int,
    angle_deg: float = 0.0,
) -> tuple[np.ndarray, CropWindow]:
    """Extract a square full-resolution ROI patch with optional in-plane rotation."""
    ox, oy = working_transform.inverse_point(working_center)
    half_orig = half_working_px / working_transform.scale
    orig_size = 2.0 * half_orig
    window = CropWindow(
        orig_x0=ox - half_orig,
        orig_y0=oy - half_orig,
        orig_size=orig_size,
        out_size=out_size,
        working_transform=working_transform,
    )
    # Build affine map from full-res portrait image directly to out_size x out_size.
    scale = out_size / orig_size
    matrix = cv2.getRotationMatrix2D((ox, oy), angle_deg, scale)
    matrix[0, 2] += out_size / 2.0 - ox
    matrix[1, 2] += out_size / 2.0 - oy
    patch = cv2.warpAffine(
        original_rgb,
        matrix,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return patch, window


def _rotate_point_about(point: tuple[float, float], origin: tuple[float, float], angle_deg: float) -> tuple[float, float]:
    rad = math.radians(-angle_deg)
    dx, dy = point[0] - origin[0], point[1] - origin[1]
    return (
        origin[0] + dx * math.cos(rad) - dy * math.sin(rad),
        origin[1] + dx * math.sin(rad) + dy * math.cos(rad),
    )


def _photometric_jitter(rgb: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.45:
        ksize = rng.choice((3, 5))
        rgb = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=rng.uniform(0.3, 1.0))

    arr = rgb.astype(np.float32) / 255.0
    arr = np.power(np.clip(arr, 1e-4, 1.0), rng.uniform(0.70, 1.40))
    contrast = rng.uniform(0.70, 1.30)
    brightness = rng.uniform(-0.12, 0.12)
    gains = np.array([rng.uniform(0.90, 1.10) for _ in range(3)], dtype=np.float32).reshape(1, 1, 3)
    arr = ((arr - 0.5) * contrast + 0.5 + brightness) * gains

    if rng.random() < 0.75:
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        theta = rng.uniform(0.0, 2.0 * math.pi)
        proj = ((xx - w / 2.0) * math.cos(theta) + (yy - h / 2.0) * math.sin(theta)) / max(w, h)
        offset = rng.uniform(-0.3, 0.3)
        steepness = rng.uniform(3.0, 9.0)
        mask = 1.0 / (1.0 + np.exp(-steepness * (proj - offset)))
        low = rng.uniform(0.40, 0.80)
        high = rng.uniform(0.95, 1.08)
        arr = arr * (low + (high - low) * mask).astype(np.float32)[:, :, None]

    if rng.random() < 0.5:
        arr = arr + np_rng.normal(0.0, rng.uniform(0.005, 0.025), size=arr.shape).astype(np.float32)

    return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)


class PotCropCNN(nn.Module):
    """Predict dial-center and orange-tip heatmaps from a tight potentiometer crop."""

    def __init__(self, base_channels: int = 16, crop_size: int = POT_CROP_SIZE) -> None:
        super().__init__()
        self.base_channels = base_channels
        self.crop_size = crop_size
        c = base_channels
        self.stem = ConvBlock(3, c, stride=2, normalization="group")         # 64x64
        self.enc2 = ConvBlock(c, c * 2, stride=2, normalization="group")     # 32x32
        self.enc3 = ConvBlock(c * 2, c * 4, stride=2, normalization="group") # 16x16
        self.dec2 = ConvBlock(c * 6, c * 2, normalization="group")
        self.dec1 = ConvBlock(c * 3, c, normalization="group")
        self.heatmap_head = nn.Conv2d(c, 2, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        stem = self.stem(image)
        enc2 = self.enc2(stem)
        enc3 = self.enc3(enc2)
        dec2 = F.interpolate(enc3, size=enc2.shape[-2:], mode="bilinear", align_corners=False)
        dec2 = self.dec2(torch.cat((dec2, enc2), dim=1))
        dec1 = F.interpolate(dec2, size=stem.shape[-2:], mode="bilinear", align_corners=False)
        dec1 = self.dec1(torch.cat((dec1, stem), dim=1))
        return self.heatmap_head(dec1)


class SwitchCropCNN(nn.Module):
    """Translation-invariant ON/OFF classifier on a tight single-switch crop."""

    def __init__(self, base_channels: int = 16, crop_size: int = SWITCH_CROP_SIZE) -> None:
        super().__init__()
        self.base_channels = base_channels
        self.crop_size = crop_size
        c = base_channels
        # Stop at 1/8 resolution (12x12) so the ~25 px switch slot stays resolved,
        # then stack one stride-1 ConvBlock so 3x3 kernels span blue tab + dark slot.
        self.features = nn.Sequential(
            ConvBlock(3, c, stride=2, normalization="group"),          # 48x48
            ConvBlock(c, c * 2, stride=2, normalization="group"),      # 24x24
            ConvBlock(c * 2, c * 4, stride=2, normalization="group"),  # 12x12
            ConvBlock(c * 4, c * 4, stride=1, normalization="group"),  # 12x12 (~40 px RF)
        )
        self.classifier = nn.Linear(c * 8, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = self.features(image)
        pooled = torch.cat(
            (F.adaptive_max_pool2d(feat, 1).flatten(1), F.adaptive_avg_pool2d(feat, 1).flatten(1)),
            dim=1,
        )
        return self.classifier(pooled).squeeze(1)


class PotCropDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Cached full-res potentiometer crop dataset with optional training jitter."""

    def __init__(
        self,
        manifest_path: Path,
        annotations_path: Path,
        split: str,
        augment: bool = False,
        seed: int = 11,
        rotation_deg: float = 8.0,
    ) -> None:
        if not 0.0 <= rotation_deg <= 180.0:
            raise ValueError("rotation_deg must be in [0, 180]")
        records = read_dataset_manifest(manifest_path)["images"]
        annotations = read_annotations(annotations_path)
        self.samples: list[dict[str, Any]] = []
        self.rotation_deg = rotation_deg
        selected = [
            (rec, annotations[rec["image_id"]])
            for rec in records
            if rec.get("split") == split
            and rec["image_id"] in annotations
            and annotations[rec["image_id"]]["status"] == "valid"
        ]
        for rec, ann in selected:
            points = [(float(ann[key][0]), float(ann[key][1])) for key in ("pot_center", "pot_tip")]
            orig = np.asarray(load_board_portrait_rgb(Path(rec["source_path"])))
            tf = LetterboxTransform(**rec["transform"])
            self.samples.append(
                {
                    "image_id": rec["image_id"],
                    "orig": orig,
                    "tf": tf,
                    "points": points,
                }
            )
        if not self.samples:
            raise ValueError(f"no valid samples matched split={split}")
        self.augment = augment
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.samples[index]
        cx, cy = item["points"][0]
        half_px = POT_CROP_HALF_PX
        angle = 0.0
        if self.augment:
            cx += self._rng.uniform(-10.0, 10.0)
            cy += self._rng.uniform(-10.0, 10.0)
            half_px *= self._rng.uniform(0.84, 1.20)
            angle = self._rng.uniform(-self.rotation_deg, self.rotation_deg)

        patch, window = extract_fullres_crop(
            item["orig"], item["tf"], (cx, cy), half_px, POT_CROP_SIZE, angle_deg=angle
        )
        crop_points = [window.working_to_crop(point) for point in item["points"]]
        if angle != 0.0:
            origin = (POT_CROP_SIZE / 2.0, POT_CROP_SIZE / 2.0)
            crop_points = [_rotate_point_about(point, origin, angle) for point in crop_points]
        if self.augment:
            patch = _photometric_jitter(patch, self._rng, self._np_rng)

        hm_size = POT_CROP_SIZE // 2
        heatmaps = torch.stack([
            gaussian_heatmap(hm_size, hm_size, (x / 2.0, y / 2.0), sigma=2.0) for x, y in crop_points
        ])
        tensor = torch.from_numpy(patch.astype(np.float32).transpose(2, 0, 1) / 255.0)
        return tensor, heatmaps, torch.tensor(crop_points, dtype=torch.float32)


class SwitchCropDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Cached full-res single-switch crops (2 samples per annotated photo)."""

    def __init__(
        self,
        manifest_path: Path,
        annotations_path: Path,
        split: str,
        augment: bool = False,
        seed: int = 11,
    ) -> None:
        records = read_dataset_manifest(manifest_path)["images"]
        annotations = read_annotations(annotations_path)
        self.samples: list[dict[str, Any]] = []
        for rec in records:
            ann = annotations.get(rec["image_id"])
            if ann is None or ann["status"] != "valid" or rec.get("split") != split:
                continue
            orig = np.asarray(load_board_portrait_rgb(Path(rec["source_path"])))
            tf = LetterboxTransform(**rec["transform"])
            pc = (float(ann["pot_center"][0]), float(ann["pot_center"][1]))
            rot = board_rotation_degrees(tuple(ann["axis_tail"]), tuple(ann["axis_head"]))
            for offset, label_key in ((LEFT_SWITCH_OFFSET, "s_left_on"), (RIGHT_SWITCH_OFFSET, "s_right_on")):
                dx, dy = rotate_board_offset(offset, rot)
                self.samples.append(
                    {
                        "orig": orig,
                        "tf": tf,
                        "center": (pc[0] + dx, pc[1] + dy),
                        "label": float(int(ann[label_key])),
                    }
                )
        if not self.samples:
            raise ValueError(f"no valid samples matched split={split}")
        self.augment = augment
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[index]
        cx, cy = item["center"]
        half_px = SWITCH_CROP_HALF_PX
        angle = 0.0
        if self.augment:
            cx += self._rng.uniform(-10.0, 10.0)
            cy += self._rng.uniform(-10.0, 10.0)
            half_px *= self._rng.uniform(0.84, 1.20)
            angle = self._rng.uniform(-6.0, 6.0)

        patch, _ = extract_fullres_crop(
            item["orig"], item["tf"], (cx, cy), half_px, SWITCH_CROP_SIZE, angle_deg=angle
        )
        if self.augment:
            if self._rng.random() < 0.5:
                # Horizontal flip preserves vertical ON(top)/OFF(bottom) while varying neighbors.
                patch = np.ascontiguousarray(patch[:, ::-1, :])
            patch = _photometric_jitter(patch, self._rng, self._np_rng)

        tensor = torch.from_numpy(patch.astype(np.float32).transpose(2, 0, 1) / 255.0)
        return tensor, torch.tensor(item["label"], dtype=torch.float32)


def train_stage2_models(
    manifest_path: Path,
    annotations_path: Path,
    output_dir: Path,
    split: str = "train",
    pot_epochs: int = 80,
    switch_epochs: int = 80,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    seed: int = 11,
    device_name: str = "cpu",
    pot_only: bool = False,
    rotation_deg: float = 8.0,
) -> dict[str, Any]:
    """Train Stage-2 PotCropCNN and SwitchCropCNN from scratch on annotated full-res crops."""
    if pot_epochs < 1 or (not pot_only and switch_epochs < 1):
        raise ValueError("each trained model needs at least one epoch")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run directory: {output_dir}")
    device = torch.device(device_name)
    torch.manual_seed(seed)

    pot_ds = PotCropDataset(
        manifest_path, annotations_path, split=split, augment=True, seed=seed, rotation_deg=rotation_deg
    )
    output_dir.mkdir(parents=True)
    pot_loader = DataLoader(pot_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    pot_model = PotCropCNN().to(device)
    pot_opt = torch.optim.Adam(pot_model.parameters(), lr=learning_rate)
    pot_sched = torch.optim.lr_scheduler.CosineAnnealingLR(pot_opt, T_max=max(1, pot_epochs), eta_min=1e-4)
    pot_model.train()
    pot_history: list[float] = []
    for _ in range(pot_epochs):
        total = 0.0
        batches = 0
        for imgs, heatmaps, _ in pot_loader:
            pot_opt.zero_grad(set_to_none=True)
            loss = spatial_heatmap_loss(pot_model(imgs.to(device)), heatmaps.to(device))
            loss.backward()
            pot_opt.step()
            total += float(loss.detach())
            batches += 1
        pot_sched.step()
        pot_history.append(total / batches)

    pot_ckpt = output_dir / "pot-crop-final.pt"
    torch.save(
        {
            "format_version": 1,
            "base_channels": pot_model.base_channels,
            "crop_size": pot_model.crop_size,
            "model_state": pot_model.state_dict(),
            "epochs": pot_epochs,
            "seed": seed,
            "rotation_deg": rotation_deg,
        },
        pot_ckpt,
    )
    summary = {
        "pot_checkpoint": str(pot_ckpt),
        "pot_final_loss": pot_history[-1],
        "pot_params": sum(p.numel() for p in pot_model.parameters()),
        "pot_training_images": len(pot_ds),
        "rotation_deg": rotation_deg,
    }
    if pot_only:
        (output_dir / "training-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    sw_ds = SwitchCropDataset(manifest_path, annotations_path, split=split, augment=True, seed=seed)
    sw_loader = DataLoader(sw_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    sw_model = SwitchCropCNN().to(device)
    sw_opt = torch.optim.Adam(sw_model.parameters(), lr=learning_rate)
    sw_sched = torch.optim.lr_scheduler.CosineAnnealingLR(sw_opt, T_max=max(1, switch_epochs), eta_min=2e-4)
    sw_model.train()
    sw_history: list[float] = []
    for epoch_idx in range(1, switch_epochs + 1):
        total = 0.0
        batches = 0
        for imgs, labels in sw_loader:
            sw_opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(sw_model(imgs.to(device)), labels.to(device))
            loss.backward()
            sw_opt.step()
            total += float(loss.detach())
            batches += 1
        sw_sched.step()
        avg_loss = total / batches
        sw_history.append(avg_loss)
        if epoch_idx % 20 == 0 or epoch_idx == 1:
            print(f"switch epoch {epoch_idx}/{switch_epochs}: loss={avg_loss:.4f}", flush=True)

    sw_ckpt = output_dir / "switch-crop-final.pt"
    torch.save(
        {
            "format_version": 1,
            "base_channels": sw_model.base_channels,
            "crop_size": sw_model.crop_size,
            "model_state": sw_model.state_dict(),
            "epochs": switch_epochs,
            "seed": seed,
        },
        sw_ckpt,
    )
    summary.update({
        "switch_checkpoint": str(sw_ckpt),
        "switch_final_loss": sw_history[-1],
        "switch_params": sum(p.numel() for p in sw_model.parameters()),
    })
    (output_dir / "training-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_pipeline(
    stage1_checkpoint_path: Path,
    pot_checkpoint_path: Path,
    switch_checkpoint_path: Path,
    device_name: str = "cpu",
) -> OscillatorPipeline:
    """Load the three final checkpoints for two-stage inference."""
    device = torch.device(device_name)
    s1_ckpt = load_checkpoint(stage1_checkpoint_path, device)
    stage1 = model_from_checkpoint(s1_ckpt, device)
    stage1.eval()

    pot_ckpt = load_checkpoint(pot_checkpoint_path, device)
    if pot_ckpt.get("slot_axis"):
        raise ValueError("slot_axis dial checkpoints are no longer supported; use a 2-channel center/tip checkpoint")
    if pot_ckpt.get("slit_tail"):
        raise ValueError("slit_tail dial checkpoints are no longer supported; use a 2-channel center/tip checkpoint")
    pot_model = PotCropCNN(
        base_channels=int(pot_ckpt["base_channels"]),
        crop_size=int(pot_ckpt["crop_size"]),
    ).to(device)
    pot_model.load_state_dict(pot_ckpt["model_state"])
    pot_model.eval()

    sw_ckpt = load_checkpoint(switch_checkpoint_path, device)
    sw_model = SwitchCropCNN(
        base_channels=int(sw_ckpt["base_channels"]),
        crop_size=int(sw_ckpt["crop_size"]),
    ).to(device)
    sw_model.load_state_dict(sw_ckpt["model_state"])
    sw_model.eval()

    return OscillatorPipeline(stage1=stage1, pot=pot_model, switch=sw_model, device=device)


def run_pipeline(
    pipeline: OscillatorPipeline,
    working_image: Image.Image,
    original_rgb: np.ndarray,
    transform: LetterboxTransform,
) -> dict[str, Any]:
    """Run Stage-1 localization followed by full-resolution Stage-2 dial and switch reads."""
    with torch.no_grad():
        s1_tensor = torch.from_numpy(pil_to_tensor_array(working_image).copy()).unsqueeze(0).to(pipeline.device)
        s1_pred = decode_batch(pipeline.stage1(s1_tensor))[0]
        s1_center = tuple(s1_pred["potentiometer"]["center_xy"])
        s1_rot = float(s1_pred["board_orientation"]["degrees"])

        pot_patch, pot_win = extract_fullres_crop(
            original_rgb, transform, s1_center, POT_CROP_HALF_PX, pipeline.pot.crop_size
        )
        pot_tensor = (
            torch.from_numpy(pot_patch.astype(np.float32).transpose(2, 0, 1) / 255.0)
            .unsqueeze(0)
            .to(pipeline.device)
        )
        pot_logits = pipeline.pot(pot_tensor)
        pts_crop = heatmap_argmax_points(pot_logits)[0]
        pred_center = pot_win.crop_to_working(tuple(pts_crop[0].tolist()))
        pred_tip = pot_win.crop_to_working(tuple(pts_crop[1].tolist()))
        pot_angle = potentiometer_angle_degrees(pred_center, pred_tip, s1_rot) if pred_center != pred_tip else None

        sw_probs: list[float] = []
        sw_states: list[int] = []
        sw_windows: list[CropWindow] = []
        sw_patches = []
        for offset in (LEFT_SWITCH_OFFSET, RIGHT_SWITCH_OFFSET):
            dx, dy = rotate_board_offset(offset, s1_rot)
            sw_patch, sw_win = extract_fullres_crop(
                original_rgb,
                transform,
                (s1_center[0] + dx, s1_center[1] + dy),
                SWITCH_CROP_HALF_PX,
                pipeline.switch.crop_size,
            )
            sw_tensor = (
                torch.from_numpy(sw_patch.astype(np.float32).transpose(2, 0, 1) / 255.0)
                .unsqueeze(0)
                .to(pipeline.device)
            )
            prob = float(torch.sigmoid(pipeline.switch(sw_tensor)).item())
            sw_probs.append(prob)
            sw_states.append(int(prob >= 0.5))
            sw_windows.append(sw_win)
            sw_patches.append(sw_patch)

    return {
        "board_rotation_deg": s1_rot,
        "pot_center_xy": pred_center,
        "pot_tip_xy": pred_tip,
        "pot_angle_deg": pot_angle,
        "switch_probs": sw_probs,
        "switch_states": sw_states,
        "pot_window": pot_win,
        "switch_windows": sw_windows,
        "pot_patch": pot_patch,
        "switch_patches": sw_patches,
    }


def draw_pipeline_overlay(
    working_bgr: np.ndarray,
    prediction: dict[str, Any],
    *,
    bar_color: tuple[int, int, int] = (230, 230, 230),
    bar_text: str | None = None,
) -> np.ndarray:
    """Draw the top summary bar, switch crop boxes, dial center, and pointer arrow."""
    ov = working_bgr.copy()
    height, width = ov.shape[:2]
    bar_height = min(34, max(0, height - 1))
    cv2.rectangle(ov, (0, 0), (width - 1, bar_height), bar_color, -1)
    if bar_text is None:
        pot_angle = prediction["pot_angle_deg"]
        angle_text = f"{pot_angle:.1f} deg" if pot_angle is not None else "unavailable"
        bar_text = f"pot={angle_text} rot={prediction['board_rotation_deg']:+.1f} deg"
    cv2.putText(
        ov,
        bar_text,
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    for name, sw_win, state, prob in zip(
        ("L", "R"),
        prediction["switch_windows"],
        prediction["switch_states"],
        prediction["switch_probs"],
    ):
        x0, y0 = (round(v) for v in sw_win.crop_to_working((0.0, 0.0)))
        x1, y1 = (round(v) for v in sw_win.crop_to_working((float(sw_win.out_size), float(sw_win.out_size))))
        color = (40, 200, 40) if state else (220, 140, 40)
        cv2.rectangle(ov, (x0, y0), (x1, y1), color, 2)
        label = f"{name}:{'ON' if state else 'OFF'} {prob:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        if name == "L":
            label_x = max(4, x0 - text_w - 6)
        else:
            label_x = min(max(4, width - text_w - 4), x1 + 6)
        label_y = max(bar_height + text_h + 4, min(height - 6, (y0 + y1 + text_h) // 2))
        cv2.putText(ov, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(ov, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    center_pt = tuple(round(v) for v in prediction["pot_center_xy"])
    tip_pt = tuple(round(v) for v in prediction["pot_tip_xy"])
    cv2.circle(ov, center_pt, 6, (0, 255, 0), 2)
    cv2.arrowedLine(ov, center_pt, tip_pt, (0, 110, 255), 3, tipLength=0.2)
    return ov


def evaluate_two_stage(
    stage1_checkpoint_path: Path,
    pot_checkpoint_path: Path,
    switch_checkpoint_path: Path,
    manifest_path: Path,
    annotations_path: Path,
    split: str,
    device_name: str = "cpu",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Stage-1 -> Stage-2 full-resolution evaluation without ground-truth crop centers."""
    pipeline = load_pipeline(stage1_checkpoint_path, pot_checkpoint_path, switch_checkpoint_path, device_name)

    records = read_dataset_manifest(manifest_path)["images"]
    annotations = read_annotations(annotations_path)
    selected = [
        (r, annotations[r["image_id"]])
        for r in records
        if r.get("split") == split and r["image_id"] in annotations and annotations[r["image_id"]]["status"] == "valid"
    ]
    if not selected:
        raise ValueError(f"no valid annotated images matched split={split}")

    orient_errs: list[float] = []
    pot_errs: list[float] = []
    center_errs: list[float] = []
    tip_errs: list[float] = []
    sw_correct = [0, 0]
    exact = 0
    per_image: list[dict[str, Any]] = []

    if output_dir:
        (output_dir / "overlays").mkdir(parents=True, exist_ok=True)

    for rec, ann in selected:
        with Image.open(rec["working_path"]) as src:
            im_work = src.convert("RGB")
        orig_rgb = np.asarray(load_board_portrait_rgb(Path(rec["source_path"])))
        tf = LetterboxTransform(**rec["transform"])

        pred = run_pipeline(pipeline, im_work, orig_rgb, tf)
        s1_rot = pred["board_rotation_deg"]
        pred_center = pred["pot_center_xy"]
        pred_tip = pred["pot_tip_xy"]
        p_pot = pred["pot_angle_deg"]
        sw_probs = pred["switch_probs"]
        sw_preds = pred["switch_states"]

        t_rot = board_rotation_degrees(tuple(ann["axis_tail"]), tuple(ann["axis_head"]))
        t_pot = potentiometer_angle_degrees(tuple(ann["pot_center"]), tuple(ann["pot_tip"]), t_rot)

        orient_errs.append(circular_error_degrees(s1_rot, t_rot))
        center_err = math.hypot(pred_center[0] - ann["pot_center"][0], pred_center[1] - ann["pot_center"][1])
        tip_err = math.hypot(pred_tip[0] - ann["pot_tip"][0], pred_tip[1] - ann["pot_tip"][1])
        pot_err = circular_error_degrees(p_pot, t_pot) if p_pot is not None else None
        center_errs.append(center_err)
        tip_errs.append(tip_err)
        if pot_err is not None:
            pot_errs.append(pot_err)

        t_sw = [int(ann["s_left_on"]), int(ann["s_right_on"])]
        sw_correct[0] += int(sw_preds[0] == t_sw[0])
        sw_correct[1] += int(sw_preds[1] == t_sw[1])
        exact += int(sw_preds == t_sw)

        per_image.append(
            {
                "image_id": rec["image_id"],
                "truth_switches": t_sw,
                "pred_switches": sw_preds,
                "switch_probs": [round(p, 4) for p in sw_probs],
                "truth_pot_deg": round(t_pot, 2),
                "pred_pot_deg": round(p_pot, 2) if p_pot is not None else None,
                "pot_angle_error_deg": round(pot_err, 2) if pot_err is not None else None,
                "pot_center_error_px": round(center_err, 2),
                "pot_tip_error_px": round(tip_err, 2),
            }
        )
        if output_dir:
            ov = cv2.imread(rec["working_path"])
            ok = sw_preds == t_sw
            bar_color = (40, 200, 40) if ok else (0, 80, 240)
            angle_text = f"{p_pot:.1f} (err={pot_err:.1f})" if p_pot is not None else "unavailable"
            bar_text = f"T:{t_sw[0]}{t_sw[1]} P:{sw_preds[0]}{sw_preds[1]} pot={angle_text} rot={s1_rot:+.1f}"
            rendered = draw_pipeline_overlay(ov, pred, bar_color=bar_color, bar_text=bar_text)
            cv2.imwrite(str(output_dir / "overlays" / f"{rec['image_id']}.jpg"), rendered)

    n = len(selected)
    sorted_pot = sorted(pot_errs)
    metrics = {
        "images": n,
        "orientation_mae_deg": sum(orient_errs) / n,
        "exact_switch_configuration_accuracy": exact / n,
        "left_switch_accuracy": sw_correct[0] / n,
        "right_switch_accuracy": sw_correct[1] / n,
        "pot_center_mean_error_px": sum(center_errs) / n,
        "pot_tip_mean_error_px": sum(tip_errs) / n,
        "pot_angle_predictions": len(pot_errs),
        "pot_angle_mae_deg": sum(pot_errs) / len(pot_errs) if pot_errs else None,
        "pot_angle_median_error_deg": sorted_pot[len(pot_errs) // 2] if pot_errs else None,
        "pot_angle_max_error_deg": max(pot_errs) if pot_errs else None,
        "pot_within_10_deg": sum(e <= 10.0 for e in pot_errs),
        "pot_within_15_deg": sum(e <= 15.0 for e in pot_errs),
        "per_image": per_image,
    }
    if output_dir:
        (output_dir / "evaluation.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
