"""Annotation quality benchmark: box matching, class confusion, and text accuracy."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from . import ocr_bench
from .schema import STAGE2_CLASSES, clamp_box

DEFAULT_IOU_THRESHOLD = 0.5
_CLASS_SET = frozenset(STAGE2_CLASSES)


def iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-union of two pixel xyxy boxes."""
    ax1, ay1, ax2, ay2 = (float(value) for value in box_a)
    bx1, by1, bx2, by2 = (float(value) for value in box_b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def normalize_class_name(value: Any) -> str:
    """Canonicalize spacing/case differences in a predicted class name."""
    return "_".join(str(value or "").strip().casefold().replace("-", " ").split())


def normalize_box(box: Any, width: int, height: int) -> tuple[list[int], bool]:
    """Convert a prediction box to clamped integer xyxy pixels.

    Fractional 0..1 boxes are scaled by the crop size. Returns the box and
    whether it was fractional. Raises ValueError for malformed/degenerate boxes.
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("malformed_box")
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError) as exc:
        raise ValueError("malformed_box") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError("malformed_box")
    fractional = all(0.0 <= value <= 1.0 for value in values) and max(values) <= 1.0
    if fractional:
        values = [
            values[0] * width,
            values[1] * height,
            values[2] * width,
            values[3] * height,
        ]
    left, right = sorted((values[0], values[2]))
    top, bottom = sorted((values[1], values[3]))
    x1, y1, x2, y2 = clamp_box((left, top, right, bottom), width, height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("degenerate_box")
    return [x1, y1, x2, y2], fractional


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_gt(path: str | Path) -> Any:
    return _read_json(path)


def load_predictions(path: str | Path) -> Any:
    return _read_json(path)


def _gt_crops(gt_payload: Any) -> dict[str, dict[str, Any]]:
    crops_raw = gt_payload.get("crops") if isinstance(gt_payload, dict) else gt_payload
    if not isinstance(crops_raw, list):
        raise ValueError("GT harus berisi daftar crops")
    crops: dict[str, dict[str, Any]] = {}
    for entry in crops_raw:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("crop") or "").strip()
        if not name:
            continue
        width = int(entry.get("width") or 0)
        height = int(entry.get("height") or 0)
        elements = []
        for element in entry.get("elements") or []:
            if not isinstance(element, dict):
                continue
            box = [float(value) for value in (element.get("box") or [])]
            if len(box) != 4:
                continue
            elements.append({
                "class_name": normalize_class_name(element.get("class_name")),
                "box": box,
                "text": str(element.get("text") or ""),
            })
        crops[name] = {"crop": name, "width": width, "height": height, "elements": elements}
    return crops


def _prediction_items(pred_payload: Any) -> list[dict[str, Any]]:
    items = pred_payload
    if isinstance(pred_payload, dict):
        items = pred_payload.get("predictions")
        if items is None:
            items = pred_payload.get("elements")
    if not isinstance(items, list):
        raise ValueError("Prediksi harus berisi daftar predictions/elements")
    return [item for item in items if isinstance(item, dict)]


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0


def _match_pairs(
    gt_items: Sequence[dict[str, Any]],
    pred_items: Sequence[dict[str, Any]],
    threshold: float,
) -> list[tuple[float, int, int]]:
    """Greedy one-to-one matching by descending IoU."""
    candidates: list[tuple[float, int, int]] = []
    for gi, gt in enumerate(gt_items):
        for pi, pred in enumerate(pred_items):
            iou = iou_xyxy(gt["box"], pred["box"])
            if iou >= threshold:
                candidates.append((iou, gi, pi))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matched: list[tuple[float, int, int]] = []
    for iou, gi, pi in candidates:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matched.append((iou, gi, pi))
    return matched


def _empty_class_stats() -> dict[str, Any]:
    return {
        "gt_count": 0,
        "pred_count": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "duplicates": 0,
        "wrong_class": 0,
        "hallucinated": 0,
        "iou_sum": 0.0,
    }


def score_predictions(
    gt_payload: Any,
    pred_payload: Any,
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, Any]:
    """Score one annotator's predictions against GT crops/elements."""
    crops = _gt_crops(gt_payload)
    raw_predictions = _prediction_items(pred_payload)
    threshold = float(iou_threshold)

    invalid: list[dict[str, Any]] = []
    valid_preds: dict[str, list[dict[str, Any]]] = {}
    for index, raw in enumerate(raw_predictions):
        crop_name = str(raw.get("crop") or "").strip()
        class_name = normalize_class_name(raw.get("class_name"))
        record = {
            "index": index,
            "crop": crop_name,
            "class_name": class_name,
            "box": raw.get("box"),
            "text": str(raw.get("text") or ""),
        }
        if crop_name not in crops:
            invalid.append({**record, "reason": "unknown_crop"})
            continue
        if class_name not in _CLASS_SET:
            invalid.append({**record, "reason": "invalid_class"})
            continue
        width = int(crops[crop_name]["width"])
        height = int(crops[crop_name]["height"])
        if width <= 0 or height <= 0:
            invalid.append({**record, "reason": "unknown_crop"})
            continue
        try:
            box, _fractional = normalize_box(raw.get("box"), width, height)
        except ValueError as exc:
            reason = str(exc) if str(exc) in {"malformed_box", "degenerate_box"} else "malformed_box"
            invalid.append({**record, "reason": reason})
            continue
        record["box"] = box
        valid_preds.setdefault(crop_name, []).append(record)

    by_class: dict[str, dict[str, Any]] = {}
    confusion: dict[str, dict[str, int]] = {}
    matched: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    extra: list[dict[str, Any]] = []
    text_mismatches: list[dict[str, Any]] = []
    text_count = text_matched = 0
    text_sim_sum = text_tf1_sum = 0.0

    for crop_name in sorted(set(crops) | set(valid_preds)):
        gt_all = list((crops.get(crop_name) or {}).get("elements") or [])
        pred_all = list(valid_preds.get(crop_name) or [])
        for gt in gt_all:
            by_class.setdefault(gt["class_name"], _empty_class_stats())["gt_count"] += 1
        for pred in pred_all:
            by_class.setdefault(pred["class_name"], _empty_class_stats())["pred_count"] += 1

        classes_here = sorted(
            {item["class_name"] for item in gt_all} | {pred["class_name"] for pred in pred_all}
        )
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        for class_name in classes_here:
            gt_indices = [i for i, item in enumerate(gt_all) if item["class_name"] == class_name]
            pred_indices = [i for i, item in enumerate(pred_all) if item["class_name"] == class_name]
            pairs = _match_pairs(
                [gt_all[i] for i in gt_indices],
                [pred_all[i] for i in pred_indices],
                threshold,
            )
            for iou, gi_local, pi_local in pairs:
                gi = gt_indices[gi_local]
                pi = pred_indices[pi_local]
                gt = gt_all[gi]
                pred = pred_all[pi]
                matched_gt.add(gi)
                matched_pred.add(pi)
                stats = by_class[class_name]
                stats["tp"] += 1
                stats["iou_sum"] += iou
                matched.append({
                    "crop": crop_name,
                    "class_name": class_name,
                    "box": list(pred["box"]),
                    "pred_box": list(pred["box"]),
                    "gt_box": [int(round(value)) for value in gt["box"]],
                    "iou": iou,
                    "text": pred.get("text", ""),
                })
                if str(gt.get("text") or "").strip():
                    scored = ocr_bench.score_element(class_name, gt["text"], pred.get("text", ""))
                    text_count += 1
                    text_sim_sum += scored["char_similarity"]
                    text_tf1_sum += scored["token_f1"]
                    if scored["matched"]:
                        text_matched += 1
                    else:
                        mismatch = {
                            "crop": crop_name,
                            "class_name": class_name,
                            "box": list(pred["box"]),
                            "gt": gt["text"],
                            "pred": pred.get("text", ""),
                            "char_similarity": scored["char_similarity"],
                            "token_f1": scored["token_f1"],
                        }
                        if class_name in ocr_bench.PRICE_CLASSES:
                            mismatch["gt_price"] = scored.get("gt_price")
                            mismatch["pred_price"] = scored.get("pred_price")
                        text_mismatches.append(mismatch)

        for gi, gt in enumerate(gt_all):
            if gi in matched_gt:
                continue
            by_class[gt["class_name"]]["fn"] += 1
            missed.append({
                "crop": crop_name,
                "class_name": gt["class_name"],
                "box": [int(round(value)) for value in gt["box"]],
                "text": gt.get("text", ""),
            })

        for _iou, gi, pi in _match_pairs(gt_all, pred_all, threshold):
            pred_class = pred_all[pi]["class_name"]
            gt_class = gt_all[gi]["class_name"]
            row = confusion.setdefault(pred_class, {})
            row[gt_class] = row.get(gt_class, 0) + 1

        for pi, pred in enumerate(pred_all):
            if pi in matched_pred:
                continue
            same_class_iou = max(
                (iou_xyxy(gt["box"], pred["box"]) for gt in gt_all if gt["class_name"] == pred["class_name"]),
                default=0.0,
            )
            best_iou = 0.0
            best_class = None
            for gt in gt_all:
                iou = iou_xyxy(gt["box"], pred["box"])
                if iou > best_iou:
                    best_iou, best_class = iou, gt["class_name"]
            if same_class_iou >= threshold:
                reason = "duplicate"
                by_class[pred["class_name"]]["duplicates"] += 1
                matched_class = pred["class_name"]
            elif best_iou >= threshold:
                reason = "wrong_class"
                by_class[pred["class_name"]]["wrong_class"] += 1
                matched_class = best_class
            else:
                reason = "hallucinated"
                by_class[pred["class_name"]]["hallucinated"] += 1
                matched_class = None
            by_class[pred["class_name"]]["fp"] += 1
            extra.append({
                "crop": crop_name,
                "class_name": pred["class_name"],
                "box": list(pred["box"]),
                "text": pred.get("text", ""),
                "reason": reason,
                "best_iou": best_iou,
                "matched_class": matched_class,
            })

    for stats in by_class.values():
        stats["precision"] = _ratio(stats["tp"], stats["tp"] + stats["fp"])
        stats["recall"] = _ratio(stats["tp"], stats["tp"] + stats["fn"])
        stats["f1"] = _f1(stats["precision"], stats["recall"])
        stats["mean_iou"] = _ratio(stats["iou_sum"], stats["tp"])
        del stats["iou_sum"]

    ordered_by_class = {name: by_class[name] for name in STAGE2_CLASSES if name in by_class}
    tp_total = sum(stats["tp"] for stats in ordered_by_class.values())
    fp_total = sum(stats["fp"] for stats in ordered_by_class.values())
    fn_total = sum(stats["fn"] for stats in ordered_by_class.values())
    precision = _ratio(tp_total, tp_total + fp_total)
    recall = _ratio(tp_total, tp_total + fn_total)
    overall = {
        "gt_count": sum(stats["gt_count"] for stats in ordered_by_class.values()),
        "pred_count": sum(stats["pred_count"] for stats in ordered_by_class.values()),
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "mean_iou": (sum(item["iou"] for item in matched) / len(matched)) if matched else 0.0,
        "duplicates": sum(stats["duplicates"] for stats in ordered_by_class.values()),
        "wrong_class": sum(stats["wrong_class"] for stats in ordered_by_class.values()),
        "hallucinated": sum(stats["hallucinated"] for stats in ordered_by_class.values()),
        "invalid_predictions": len(invalid),
    }
    text = {
        "count": text_count,
        "matched": text_matched,
        "accuracy": _ratio(text_matched, text_count),
        "mean_char_similarity": _ratio(text_sim_sum, text_count),
        "mean_token_f1": _ratio(text_tf1_sum, text_count),
        "mismatches": text_mismatches,
    }
    return {
        "overall": overall,
        "by_class": ordered_by_class,
        "confusion": confusion,
        "text": text,
        "matched": matched,
        "missed": missed,
        "extra": extra,
        "invalid_predictions": invalid,
    }


def _parse_pred_specs(specs: Sequence[str], parser: argparse.ArgumentParser) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for spec in specs:
        if "=" not in spec:
            parser.error(f"--pred harus berformat NAME=PATH: {spec!r}")
        name, raw_path = spec.split("=", 1)
        name = name.strip()
        if not name or not raw_path.strip():
            parser.error(f"--pred harus berformat NAME=PATH: {spec!r}")
        if name in seen:
            parser.error(f"nama model duplikat: {name!r}")
        seen.add(name)
        parsed.append((name, Path(raw_path.strip())))
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="Skor prediksi anotasi terhadap GT")
    score.add_argument("--gt", type=Path, required=True)
    score.add_argument("--pred", action="append", required=True, metavar="NAME=PATH")
    score.add_argument("--out", type=Path, default=None)
    score.add_argument("--iou", type=float, default=DEFAULT_IOU_THRESHOLD)
    args = parser.parse_args(argv)

    if args.command == "score":
        gt_payload = load_gt(args.gt)
        models: dict[str, Any] = {}
        for name, path in _parse_pred_specs(args.pred, parser):
            models[name] = score_predictions(
                gt_payload,
                load_predictions(path),
                iou_threshold=args.iou,
            )
        summary = {"iou_threshold": args.iou, "gt": str(args.gt), "models": models}
        rendered = json.dumps(summary, ensure_ascii=False, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered + "\n", encoding="utf-8")
            for name, result in models.items():
                overall = result["overall"]
                print(
                    f"{name}: TP={overall['tp']} FP={overall['fp']} FN={overall['fn']} "
                    f"P={overall['precision']:.3f} R={overall['recall']:.3f} F1={overall['f1']:.3f} "
                    f"mIoU={overall['mean_iou']:.3f} text={result['text']['matched']}/{result['text']['count']}"
                )
        else:
            print(rendered)
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
