"""Generate Stage-2 draft prelabels for card crops using a trained YOLO detector."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Iterable, Sequence

from . import pipeline, schema
from .run_pipeline import load_bgr

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def detection_rows(
    detections: Iterable[pipeline.Detection],
    classes: Sequence[str],
    width: int,
    height: int,
    *,
    min_box_side: int = 6,
) -> list[tuple[int, float, float, float, float]]:
    """Convert detector output into YOLO label rows, dropping tiny/invalid boxes."""
    class_ids = {name: index for index, name in enumerate(classes)}
    rows: list[tuple[int, float, float, float, float]] = []
    for detection in detections:
        class_id = class_ids.get(detection.class_name)
        if class_id is None:
            continue
        box = schema.clamp_box(detection.box, width, height)
        if box[2] - box[0] < min_box_side or box[3] - box[1] < min_box_side:
            continue
        rows.append(schema.box_to_yolo(box, width, height, class_id))
    return rows


def predict_prelabels(
    images_dir: Path,
    out_dir: Path,
    detect: Callable,
    *,
    classes: Sequence[str] = schema.STAGE2_CLASSES,
    min_box_side: int = 6,
    only_missing: bool = False,
) -> dict[str, int]:
    """Run a detector on every crop image and write draft YOLO label files."""
    images_dir = Path(images_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    for path in paths:
        target = out_dir / f"{path.stem}.txt"
        if only_missing and target.exists() and target.read_text(encoding="utf-8").strip():
            continue
        image = load_bgr(path)
        height, width = image.shape[:2]
        rows = detection_rows(
            detect(image), classes, width, height, min_box_side=min_box_side
        )
        schema.save_yolo_labels(target, rows)
        counts[path.stem] = len(rows)
        print(f"{path.name}: {len(rows)} box(es)")
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Folder crop kartu")
    parser.add_argument("--out", type=Path, required=True, help="Folder label draft keluaran")
    parser.add_argument("--weights", type=Path, required=True, help="Bobot Stage-2 (.pt/.onnx)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--min-box-side", type=int, default=6)
    parser.add_argument("--device", default=None)
    parser.add_argument("--only-missing", action="store_true")
    args = parser.parse_args(argv)

    detect = pipeline.UltralyticsDetector(
        args.weights,
        "stage2",
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    counts = predict_prelabels(
        args.images,
        args.out,
        detect,
        min_box_side=args.min_box_side,
        only_missing=args.only_missing,
    )
    print(f"Selesai: {len(counts)} gambar, {sum(counts.values())} box")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(argv))
