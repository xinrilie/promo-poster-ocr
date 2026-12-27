"""Export Stage-1 product-card crops for Stage-2 element annotation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from . import schema
from .pipeline import Detector

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MANIFEST_FIELDS = ["source_image", "crop_image", "confidence", "x1", "y1", "x2", "y2"]


def crop_card(
    image: np.ndarray, box: Sequence[float], padding: float = 0.0
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop one card from a BGR image with padding relative to card size."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = schema.clamp_box(box, width, height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Box card degenerate: {box!r}")
    pad_x = round((x2 - x1) * padding)
    pad_y = round((y2 - y1) * padding)
    left, top = max(0, x1 - pad_x), max(0, y1 - pad_y)
    right, bottom = min(width, x2 + pad_x), min(height, y2 + pad_y)
    return image[top:bottom, left:right].copy(), (left, top, right, bottom)


def load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


def export_cards(
    images_dir: Path,
    out_dir: Path,
    detector: Detector,
    *,
    min_confidence: float = 0.25,
    padding: float = 0.015,
) -> list[dict[str, object]]:
    """Detect product cards on each image and save card crops plus crops.csv."""
    images_dir = Path(images_dir)
    out_dir = Path(out_dir)
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ) if images_dir.exists() else []
    for path in paths:
        image = load_bgr(path)
        detections = [
            detection for detection in detector(image)
            if detection.class_name == "product_card" and detection.confidence >= min_confidence
        ]
        detections.sort(key=lambda detection: (detection.box[1], detection.box[0]))
        for index, detection in enumerate(detections, 1):
            try:
                crop, box = crop_card(image, detection.box, padding=padding)
            except ValueError:
                continue
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            crop_name = f"{path.stem}__card_{index:02d}.png"
            Image.fromarray(crop[:, :, ::-1]).save(images_out / crop_name)
            rows.append({
                "source_image": path.name,
                "crop_image": crop_name,
                "confidence": round(float(detection.confidence), 4),
                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],
            })
    with (out_dir / "crops.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def export_cards_from_labels(
    images_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    *,
    class_id: int = 0,
    padding: float = 0.015,
    min_side: int = 16,
) -> list[dict[str, object]]:
    """Save accurate card crops directly from ground-truth YOLO labels.

    Use this instead of a detector while Stage 1 is still weak: crops come from
    annotated `product_card` boxes (class 0 by default), sorted top-to-bottom
    then left-to-right. Manifest rows use confidence 1.0 (ground truth).
    """
    images_dir, labels_dir, out_dir = Path(images_dir), Path(labels_dir), Path(out_dir)
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ) if images_dir.exists() else []
    for path in paths:
        label_path = labels_dir / f"{path.stem}.txt"
        label_rows = [
            row for row in schema.load_yolo_labels(label_path, max(3, class_id + 1))
            if int(row[0]) == class_id
        ]
        if not label_rows:
            continue
        image = load_bgr(path)
        height, width = image.shape[:2]
        boxes = []
        for label_class, cx, cy, bw, bh in label_rows:
            _, x1, y1, x2, y2 = schema.yolo_to_box(label_class, cx, cy, bw, bh, width, height)
            boxes.append((x1, y1, x2, y2))
        boxes.sort(key=lambda box: (box[1], box[0]))
        for index, raw_box in enumerate(boxes, 1):
            try:
                crop, box = crop_card(image, raw_box, padding=padding)
            except ValueError:
                continue
            if crop.shape[0] < min_side or crop.shape[1] < min_side:
                continue
            crop_name = f"{path.stem}__card_{index:02d}.png"
            Image.fromarray(crop[:, :, ::-1]).save(images_out / crop_name)
            rows.append({
                "source_image": path.name,
                "crop_image": crop_name,
                "confidence": 1.0,
                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],
            })
    with (out_dir / "crops.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, default=None, help="Ekspor crop dari label GT (akurat, tanpa model)")
    parser.add_argument("--weights", type=Path, default=None, help="Bobot detektor Stage 1 (alternatif dari --labels-dir)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--padding", type=float, default=0.015)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    if args.labels_dir is not None:
        rows = export_cards_from_labels(
            args.images, args.labels_dir, args.out, padding=args.padding
        )
        source = f"label GT ({args.labels_dir})"
    elif args.weights is not None:
        from .pipeline import UltralyticsDetector

        detector = UltralyticsDetector(
            args.weights, "stage1", imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device
        )
        rows = export_cards(
            args.images,
            args.out,
            detector,
            min_confidence=args.min_confidence,
            padding=args.padding,
        )
        source = f"detektor ({args.weights.name})"
    else:
        parser.error("Isi --labels-dir (disarankan) atau --weights")
    print(f"Exported {len(rows)} card crops dari {source} -> {args.out / 'images'}")
    print(f"Manifest: {args.out / 'crops.csv'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
