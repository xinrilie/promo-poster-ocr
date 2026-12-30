"""OCR text benchmark: oracle boxes + copy-accuracy scoring per field class."""
from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .pipeline import parse_rupiah

PRICE_CLASSES = frozenset({"normal_price", "promo_price"})
NAME_CLASSES = frozenset({"product_name"})
NAME_MATCH_THRESHOLD = 0.85
NAME_TOKEN_F1_THRESHOLD = 0.8
_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+")


def normalize_ocr_text(text: Any) -> str:
    """Casefold and keep only alphanumeric tokens for fuzzy comparison."""
    return " ".join(_TOKEN_RE.findall(str(text or "").casefold()))


def token_f1(ground_truth: str, predicted: str) -> float:
    gt_tokens = Counter(normalize_ocr_text(ground_truth).split())
    pred_tokens = Counter(normalize_ocr_text(predicted).split())
    if not gt_tokens and not pred_tokens:
        return 1.0
    if not gt_tokens or not pred_tokens:
        return 0.0
    overlap = sum((gt_tokens & pred_tokens).values())
    precision = overlap / sum(pred_tokens.values())
    recall = overlap / sum(gt_tokens.values())
    return (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0


def char_similarity(ground_truth: str, predicted: str) -> float:
    gt_norm = normalize_ocr_text(ground_truth)
    pred_norm = normalize_ocr_text(predicted)
    if not gt_norm and not pred_norm:
        return 1.0
    if not gt_norm or not pred_norm:
        return 0.0
    return difflib.SequenceMatcher(None, gt_norm, pred_norm).ratio()


def score_element(
    class_name: str,
    gt_text: str,
    pred_text: str,
    *,
    name_threshold: float = NAME_MATCH_THRESHOLD,
) -> dict[str, Any]:
    similarity = char_similarity(gt_text, pred_text)
    tf1 = token_f1(gt_text, pred_text)
    gt_norm = normalize_ocr_text(gt_text)
    pred_norm = normalize_ocr_text(pred_text)
    result: dict[str, Any] = {
        "matched": False,
        "char_similarity": similarity,
        "token_f1": tf1,
    }
    if class_name in PRICE_CLASSES:
        gt_price = parse_rupiah(gt_text)
        pred_price = parse_rupiah(pred_text)
        matched = (pred_price == gt_price and gt_price is not None) or (
            gt_price is None and gt_norm == pred_norm and gt_norm != ""
        )
        result.update({
            "matched": matched,
            "gt_price": gt_price,
            "pred_price": pred_price,
            "parse_ok": pred_price is not None,
        })
        return result
    if class_name in NAME_CLASSES:
        result.update({
            "matched": gt_norm == pred_norm or similarity >= name_threshold or tf1 >= NAME_TOKEN_F1_THRESHOLD,
            "exact": gt_norm == pred_norm,
        })
        return result
    result["matched"] = gt_norm == pred_norm and gt_norm != ""
    return result


def load_gt(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload.get("elements") or [])
    return list(payload)


def load_predictions(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload.get("predictions") or payload.get("elements") or [])
    return list(payload)


def score_predictions(
    gt_elements: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    *,
    name_threshold: float = NAME_MATCH_THRESHOLD,
) -> dict[str, Any]:
    gt_list = list(gt_elements)
    pred_list = list(predictions)
    gt_ids = {str(item.get("id")) for item in gt_list}
    pred_by_id: dict[str, dict[str, Any]] = {}
    extra_predictions = 0
    for prediction in pred_list:
        pred_id = str(prediction.get("id"))
        if pred_id in pred_by_id or pred_id not in gt_ids:
            extra_predictions += 1
            continue
        pred_by_id[pred_id] = prediction
    class_stats: dict[str, dict[str, Any]] = {}
    mismatches: list[dict[str, Any]] = []
    total = matched_count = missing_predictions = 0
    sim_sum = tf1_sum = 0.0
    for gt in gt_list:
        gt_id = str(gt.get("id"))
        class_name = str(gt.get("class_name") or "")
        gt_text = str(gt.get("text") or "")
        prediction = pred_by_id.get(gt_id)
        if prediction is None:
            missing_predictions += 1
        pred_text = str((prediction or {}).get("text") or "")
        scored = score_element(class_name, gt_text, pred_text, name_threshold=name_threshold)
        total += 1
        sim_sum += scored["char_similarity"]
        tf1_sum += scored["token_f1"]
        if scored["matched"]:
            matched_count += 1
        stats = class_stats.setdefault(class_name, {
            "count": 0,
            "matched": 0,
            "missing_predictions": 0,
            "char_similarity_sum": 0.0,
            "token_f1_sum": 0.0,
            "exact": 0,
            "parse_ok": 0,
        })
        stats["count"] += 1
        stats["matched"] += int(scored["matched"])
        stats["missing_predictions"] += int(prediction is None)
        stats["char_similarity_sum"] += scored["char_similarity"]
        stats["token_f1_sum"] += scored["token_f1"]
        stats["exact"] += int(scored.get("exact", scored["matched"] and normalize_ocr_text(gt_text) == normalize_ocr_text(pred_text)))
        stats["parse_ok"] += int(scored.get("parse_ok", False))
        if not scored["matched"]:
            mismatches.append({
                "id": gt_id,
                "crop": gt.get("crop"),
                "class_name": class_name,
                "gt": gt_text,
                "pred": pred_text,
                "char_similarity": scored["char_similarity"],
                "token_f1": scored["token_f1"],
                **({k: scored[k] for k in ("gt_price", "pred_price")} if class_name in PRICE_CLASSES else {}),
            })
    by_class: dict[str, dict[str, Any]] = {}
    for class_name, stats in class_stats.items():
        count = stats["count"]
        entry: dict[str, Any] = {
            "count": count,
            "matched": stats["matched"],
            "accuracy": stats["matched"] / count if count else 0.0,
            "missing_predictions": stats["missing_predictions"],
            "mean_char_similarity": stats["char_similarity_sum"] / count if count else 0.0,
            "mean_token_f1": stats["token_f1_sum"] / count if count else 0.0,
            "exact_rate": stats["exact"] / count if count else 0.0,
        }
        if class_name in PRICE_CLASSES:
            entry["parse_rate"] = stats["parse_ok"] / count if count else 0.0
        by_class[class_name] = entry
    return {
        "overall": {
            "count": total,
            "matched": matched_count,
            "accuracy": matched_count / total if total else 0.0,
            "mean_char_similarity": sim_sum / total if total else 0.0,
            "mean_token_f1": tf1_sum / total if total else 0.0,
            "missing_predictions": missing_predictions,
            "extra_predictions": extra_predictions,
        },
        "by_class": by_class,
        "mismatches": mismatches,
    }


def _read_gt_elements(gt_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload.get("elements") or []), payload
    return list(payload), {}


def run_ocr_on_elements(
    elements: Sequence[dict[str, Any]],
    *,
    load_image: Callable[[str], np.ndarray],
    ocr_text: Callable[[np.ndarray], str],
    pad: float = 0.0,
) -> list[dict[str, Any]]:
    """Run OCR on oracle boxes; returns one prediction record per element id."""
    cache: dict[str, np.ndarray] = {}
    predictions: list[dict[str, Any]] = []
    for element in elements:
        crop_name = str(element.get("crop") or "")
        if crop_name not in cache:
            cache[crop_name] = load_image(crop_name)
        image = cache[crop_name]
        height, width = image.shape[:2]
        box = element.get("box") or [0, 0, 0, 0]
        x1, y1, x2, y2 = (float(value) for value in box)
        pad_x = (x2 - x1) * float(pad)
        pad_y = (y2 - y1) * float(pad)
        left = min(max(0, int(round(x1 - pad_x))), width)
        top = min(max(0, int(round(y1 - pad_y))), height)
        right = min(max(0, int(round(x2 + pad_x))), width)
        bottom = min(max(0, int(round(y2 + pad_y))), height)
        crop = image[top:bottom, left:right]
        text_for = getattr(ocr_text, "text_for", None)
        if callable(text_for):
            text = str(text_for(crop, element.get("class_name")) or "").strip()
        else:
            text = str(ocr_text(crop) or "").strip()
        predictions.append({
            "id": element.get("id"),
            "crop": crop_name,
            "class_name": element.get("class_name"),
            "box": [left, top, right, bottom],
            "text": text,
        })
    return predictions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="Hitung skor teks prediksi terhadap ground truth")
    score.add_argument("--gt", type=Path, required=True)
    score.add_argument("--pred", type=Path, required=True)
    score.add_argument("--out", type=Path, default=None)
    score.add_argument("--name-threshold", type=float, default=NAME_MATCH_THRESHOLD)
    predict = sub.add_parser("predict", help="Jalankan OCR pada box oracle dari file GT")
    predict.add_argument("--gt", type=Path, required=True)
    predict.add_argument("--images-dir", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--pad", type=float, default=0.0)
    args = parser.parse_args(argv)

    if args.command == "score":
        result = score_predictions(
            load_gt(args.gt),
            load_predictions(args.pred),
            name_threshold=args.name_threshold,
        )
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0

    from . import pipeline
    from .run_pipeline import load_bgr

    elements, _ = _read_gt_elements(args.gt)
    images = {
        path.stem: path for path in Path(args.images_dir).iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    }
    ocr = pipeline.RapidOCRText()

    def load_image(crop_name: str) -> np.ndarray:
        path = images.get(crop_name)
        if path is None:
            raise FileNotFoundError(f"Gambar crop tidak ditemukan: {crop_name}")
        return load_bgr(path)

    predictions = run_ocr_on_elements(elements, load_image=load_image, ocr_text=ocr, pad=args.pad)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(predictions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(predictions)} prediksi ditulis ke {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
