"""Run Stage-2 YOLO + per-box OCR on card crops to produce annotation JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from . import pipeline, schema
from .run_pipeline import load_bgr

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ANNOTATOR_NAME = "ocr-pipeline-stage2"


def annotate_crop(
    image: Any,
    detect: Callable[[Any], Sequence[pipeline.Detection]],
    ocr_text: Callable | Any,
    *,
    crop_name: str,
    min_element_confidence: float = 0.0,
    min_box_size: int = 6,
) -> list[dict[str, Any]]:
    """Detect Stage-2 elements on one crop and OCR each text-bearing box."""
    height, width = image.shape[:2]
    detections = sorted(
        (det for det in detect(image) if det.class_name in schema.STAGE2_CLASSES),
        key=lambda det: (det.box[1], det.box[0]),
    )
    predictions: list[dict[str, Any]] = []
    for detection in detections:
        if detection.confidence < float(min_element_confidence):
            continue
        box = schema.clamp_box(detection.box, width, height)
        if box[2] - box[0] < int(min_box_size) or box[3] - box[1] < int(min_box_size):
            continue
        text = ""
        if detection.class_name in schema.OCR_CLASSES:
            x1, y1, x2, y2 = box
            clip = image[y1:y2, x1:x2]
            text_for = getattr(ocr_text, "text_for", None)
            if callable(text_for):
                text = str(text_for(clip, detection.class_name) or "").strip()
            elif callable(ocr_text):
                text = str(ocr_text(clip) or "").strip()
        predictions.append({
            "crop": str(crop_name),
            "class_name": detection.class_name,
            "box": list(box),
            "text": text,
            "confidence": round(float(detection.confidence), 4),
        })
    return predictions


def predict_folder(
    images_dir: str | Path,
    out_path: str | Path,
    detect: Callable[[Any], Sequence[pipeline.Detection]],
    ocr_text: Callable | Any,
    *,
    annotator: str = ANNOTATOR_NAME,
    min_element_confidence: float = 0.25,
    min_box_size: int = 6,
) -> dict[str, Any]:
    """Annotate every image in a folder and write annotation-bench compatible JSON."""
    images_dir = Path(images_dir)
    paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    predictions: list[dict[str, Any]] = []
    for path in paths:
        image = load_bgr(path)
        predictions.extend(annotate_crop(
            image,
            detect,
            ocr_text,
            crop_name=path.stem,
            min_element_confidence=min_element_confidence,
            min_box_size=min_box_size,
        ))
    payload = {
        "annotator": annotator,
        "crop_count": len(paths),
        "predictions": predictions,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Folder crop kartu")
    parser.add_argument("--weights", type=Path, required=True, help="Bobot Stage-2 (.pt/.onnx)")
    parser.add_argument("--out", type=Path, required=True, help="Path JSON prediksi anotasi")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--min-box-size", type=int, default=6)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    detect = pipeline.UltralyticsDetector(
        args.weights,
        "stage2",
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    ocr = pipeline.RapidOCRText()
    payload = predict_folder(
        args.images,
        args.out,
        detect,
        ocr,
        min_element_confidence=args.conf,
        min_box_size=args.min_box_size,
    )
    print(f"{len(payload['predictions'])} prediksi dari {payload['crop_count']} crop ditulis ke {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
