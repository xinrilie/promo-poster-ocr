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
BADGE_CLASSES = frozenset({"discount_badge", "promo_badge", "bundle_badge"})
PRICE_CLASSES = frozenset({"normal_price", "promo_price"})
PROMO_KEYWORDS = (
    "hemat", "gratis", "beli", "hanya", "tebus", "spesial", "member",
    "diskon", "potong", "promo", "extra", "isi", "%",
)
REVIEW_CONFIDENCE = 0.4
MIN_PRICE_RUPIAH = 100


def _has_promo_keyword(text: str) -> bool:
    lowered = str(text).lower()
    return any(keyword in lowered for keyword in PROMO_KEYWORDS)


def _area(box: Sequence[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection(a: Sequence[int], b: Sequence[int]) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    inter = _intersection(a, b)
    if not inter:
        return 0.0
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _containment(box: Sequence[int], container: Sequence[int]) -> float:
    area = _area(box)
    return _intersection(box, container) / area if area else 0.0


def _overlapping_same_class(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["class_name"] != b["class_name"]:
        return False
    a_box, b_box = a["box"], b["box"]
    return (
        _iou(a_box, b_box) >= 0.5
        or _containment(a_box, b_box) >= 0.7
        or _containment(b_box, a_box) >= 0.7
    )


def dedupe_predictions(predictions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse same-class overlap components, keeping the largest-area box."""
    parent = list(range(len(predictions)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(len(predictions)):
        for j in range(i + 1, len(predictions)):
            if _overlapping_same_class(predictions[i], predictions[j]):
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(len(predictions)):
        groups.setdefault(find(i), []).append(i)
    kept: list[dict[str, Any]] = []
    for members in groups.values():
        best = max(
            members,
            key=lambda i: (
                _area(predictions[i]["box"]),
                float(predictions[i].get("confidence", 0.0)),
            ),
        )
        kept.append(predictions[best])
    kept.sort(key=lambda p: (p["box"][1], p["box"][0]))
    return kept


def filter_labels_inside_product_image(
    predictions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop any non-product_image label inside a product_image box."""
    product_images = [
        prediction for prediction in predictions
        if prediction["class_name"] == "product_image"
    ]
    kept: list[dict[str, Any]] = []
    for prediction in predictions:
        if prediction["class_name"] != "product_image" and any(
            _containment(prediction["box"], image["box"]) >= 0.8
            for image in product_images
        ):
            continue
        kept.append(prediction)
    return kept


def needs_review(prediction: dict[str, Any]) -> bool:
    if float(prediction.get("confidence", 0.0)) < REVIEW_CONFIDENCE:
        return True
    if prediction["class_name"] in schema.OCR_CLASSES and not str(prediction.get("text", "")).strip():
        return True
    if prediction["class_name"] in PRICE_CLASSES:
        amount = pipeline.parse_rupiah(prediction.get("text"))
        if amount is None or amount < MIN_PRICE_RUPIAH:
            return True
    if prediction["class_name"] in BADGE_CLASSES and not _has_promo_keyword(
        prediction.get("text", "")
    ):
        return True
    return False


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
    predictions = filter_labels_inside_product_image(dedupe_predictions(predictions))
    for prediction in predictions:
        prediction["needs_review"] = needs_review(prediction)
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
