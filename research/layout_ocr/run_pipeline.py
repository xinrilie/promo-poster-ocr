"""CLI to run the two-stage layout OCR pipeline on poster images or a folder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from . import evaluate, pipeline

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_bgr(path: Path) -> np.ndarray:
    """Load an image as a BGR numpy array using Pillow (no OpenCV requirement)."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Satu gambar poster")
    parser.add_argument("--images", type=Path, help="Folder berisi banyak poster")
    parser.add_argument("--stage1-weights", type=Path, required=True)
    parser.add_argument("--stage2-weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Path JSON keluaran")
    parser.add_argument("--min-card-confidence", type=float, default=0.25)
    parser.add_argument("--min-element-confidence", type=float, default=0.25)
    parser.add_argument("--stage1-imgsz", type=int, default=1024, help="Ukuran input Stage-1 (poster penuh)")
    parser.add_argument("--stage2-imgsz", type=int, default=640, help="Ukuran input Stage-2 (crop kartu)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    if not args.image and not args.images:
        parser.error("Pakai --image atau --images")
    if args.image:
        paths = [args.image]
    else:
        paths = sorted(
            path for path in args.images.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    if not paths:
        print("Tidak ada gambar untuk diproses")
        return 1

    stage1 = pipeline.UltralyticsDetector(
        args.stage1_weights,
        "stage1",
        imgsz=args.stage1_imgsz,
        conf=args.min_card_confidence,
        device=args.device,
    )
    stage2 = pipeline.UltralyticsDetector(
        args.stage2_weights,
        "stage2",
        imgsz=args.stage2_imgsz,
        conf=args.min_element_confidence,
        device=args.device,
    )
    ocr = pipeline.RapidOCRText()

    output = []
    for path in paths:
        image = load_bgr(path)
        analysis = pipeline.analyze_poster(
            image,
            stage1,
            stage2,
            ocr,
            min_card_confidence=args.min_card_confidence,
            min_element_confidence=args.min_element_confidence,
        )
        output.append({
            "image": str(path),
            "analysis": analysis,
            "pairs": evaluate.extract_pairs(analysis),
        })
        print(f"{path.name}: {len(analysis['cards'])} card(s), {len(output[-1]['pairs'])} pair(s)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
