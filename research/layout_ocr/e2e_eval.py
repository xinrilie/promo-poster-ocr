"""End-to-end poster evaluation: Stage-1 -> Stage-2 -> OCR in poster coordinates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import ocr_bench, schema
from .annotation_bench import iou_xyxy, normalize_class_name

DEFAULT_CARD_PADDING = 0.015
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def derive_crop_roi(
    card_boxes: Sequence[Sequence[float]],
    card_index: int,
    width: int,
    height: int,
    padding: float = DEFAULT_CARD_PADDING,
) -> list[int]:
    """Rebuild the padded crop ROI for 1-based card index sorted by (y1, x1)."""
    boxes = sorted(
        ([float(value) for value in box] for box in card_boxes),
        key=lambda box: (box[1], box[0]),
    )
    index = int(card_index)
    if index < 1 or index > len(boxes):
        raise ValueError(f"indeks card {index} di luar rentang 1..{len(boxes)}")
    x1, y1, x2, y2 = boxes[index - 1]
    pad_x = round((x2 - x1) * float(padding))
    pad_y = round((y2 - y1) * float(padding))
    left = max(0, int(round(x1 - pad_x)))
    top = max(0, int(round(y1 - pad_y)))
    right = min(int(width), int(round(x2 + pad_x)))
    bottom = min(int(height), int(round(y2 + pad_y)))
    if right <= left or bottom <= top:
        raise ValueError(f"ROI crop card {index} degenerate: {(left, top, right, bottom)}")
    return [left, top, right, bottom]


def _find_label_file(root: Path, split: str, stem: str) -> Path | None:
    for candidate_split in (split, "train", "val", "test"):
        path = Path(root) / candidate_split / f"{stem}.txt"
        if path.exists():
            return path
    return None


def _load_poster_images(
    stage1_root: Path, split: str, posters: Sequence[str] | None
) -> list[Path]:
    image_dir = Path(stage1_root) / "images" / split
    paths = (
        sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if image_dir.exists()
        else []
    )
    if posters is None:
        return paths
    wanted = {str(name) for name in posters}
    found = {path.stem: path for path in paths}
    missing = wanted - set(found)
    if missing:
        for other_split in ("train", "val"):
            other_dir = Path(stage1_root) / "images" / other_split
            if not other_dir.exists():
                continue
            for path in other_dir.iterdir():
                if path.is_file() and path.stem in missing and path.suffix.lower() in IMAGE_SUFFIXES:
                    found[path.stem] = path
        missing = wanted - set(found)
    if missing:
        raise FileNotFoundError(f"Poster tidak ditemukan di {image_dir}: {sorted(missing)}")
    return [found[name] for name in sorted(wanted)]


def _stage1_elements(label_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    rows = schema.load_yolo_labels(label_path, len(schema.STAGE1_CLASSES))
    elements: list[dict[str, Any]] = []
    for class_id, cx, cy, bw, bh in rows:
        _, x1, y1, x2, y2 = schema.yolo_to_box(class_id, cx, cy, bw, bh, width, height)
        elements.append({
            "class_name": schema.STAGE1_CLASSES[class_id],
            "box": [x1, y1, x2, y2],
        })
    return elements


def load_text_elements(text_gt: Any) -> list[dict[str, Any]]:
    """Load optional OCR text GT elements (list or dict with 'elements')."""
    if text_gt is None:
        return []
    payload = text_gt
    if isinstance(text_gt, (str, Path)):
        payload = json.loads(Path(text_gt).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        items = payload.get("elements") or []
    else:
        items = payload or []
    elements: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        crop = str(item.get("crop") or "").strip()
        class_name = normalize_class_name(item.get("class_name"))
        text = str(item.get("text") or "")
        box = item.get("box")
        if not crop or not text.strip() or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            box_values = [float(value) for value in box]
        except (TypeError, ValueError):
            continue
        elements.append({
            "crop": crop,
            "class_name": class_name,
            "box": box_values,
            "text": text,
        })
    return elements


def _attach_text(elements: list[dict[str, Any]], text_elements: Sequence[dict[str, Any]]) -> None:
    index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for text_element in text_elements:
        index.setdefault((text_element["crop"], text_element["class_name"]), []).append({
            "box": text_element["box"],
            "text": text_element["text"],
            "used": False,
        })
    for element in elements:
        candidates = index.get((element["crop"], element["class_name"]), [])
        best = None
        best_iou = 0.0
        for candidate in candidates:
            if candidate["used"]:
                continue
            iou = iou_xyxy(element["crop_box"], candidate["box"])
            if iou >= 0.5 and (best is None or iou > best_iou):
                best, best_iou = candidate, iou
        if best is not None:
            element["text"] = best["text"]
            best["used"] = True


def build_poster_ground_truth(
    stage1_root: str | Path,
    stage2_dir: str | Path,
    *,
    split: str = "val",
    posters: Sequence[str] | None = None,
    padding: float = DEFAULT_CARD_PADDING,
    text_gt: Any = None,
) -> dict[str, Any]:
    """Build full-poster Stage-1 and Stage-2 GT by placing crop labels on posters."""
    from PIL import Image

    stage1_root = Path(stage1_root)
    stage2_dir = Path(stage2_dir)
    poster_images = _load_poster_images(stage1_root, split, posters)
    text_elements = load_text_elements(text_gt)
    posters_out: dict[str, Any] = {}
    label_root = stage1_root / "labels"
    stage2_label_dir = stage2_dir / "labels" / split

    for image_path in poster_images:
        poster = image_path.stem
        with Image.open(image_path) as image:
            width, height = image.size
        label_path = _find_label_file(label_root, split, poster)
        if label_path is None:
            raise FileNotFoundError(f"Label Stage-1 tidak ditemukan untuk {poster}")
        stage1_elements = _stage1_elements(label_path, width, height)
        card_boxes = [
            element["box"] for element in stage1_elements
            if element["class_name"] == "product_card"
        ]
        card_rois: dict[str, list[int]] = {}
        elements: list[dict[str, Any]] = []
        crop_paths = (
            sorted(stage2_label_dir.glob(f"{poster}__*.txt"))
            if stage2_label_dir.exists()
            else []
        )
        for crop_label in crop_paths:
            crop = crop_label.stem
            if not crop.startswith(f"{poster}__"):
                continue
            try:
                card_index = int(crop.split("__card_")[1])
            except (IndexError, ValueError):
                continue
            roi = derive_crop_roi(card_boxes, card_index, width, height, padding=padding)
            crop_width = roi[2] - roi[0]
            crop_height = roi[3] - roi[1]
            card_rois[crop] = roi
            rows = schema.load_yolo_labels(crop_label, len(schema.STAGE2_CLASSES))
            for sequence, (class_id, cx, cy, bw, bh) in enumerate(rows):
                _, x1, y1, x2, y2 = schema.yolo_to_box(
                    class_id, cx, cy, bw, bh, crop_width, crop_height
                )
                elements.append({
                    "id": f"{crop}:{sequence:02d}",
                    "crop": crop,
                    "class_name": schema.STAGE2_CLASSES[class_id],
                    "box": [roi[0] + x1, roi[1] + y1, roi[0] + x2, roi[1] + y2],
                    "crop_box": [x1, y1, x2, y2],
                    "text": "",
                })
        _attach_text(elements, text_elements)
        posters_out[poster] = {
            "image": str(image_path),
            "width": width,
            "height": height,
            "stage1_elements": stage1_elements,
            "annotated_cards": [
                {"crop": crop, "box": roi} for crop, roi in sorted(card_rois.items())
            ],
            "elements": elements,
        }
    return {"posters": posters_out}


def _empty_stats() -> dict[str, Any]:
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


def _match_pairs(
    gt_items: Sequence[dict[str, Any]],
    pred_items: Sequence[dict[str, Any]],
    threshold: float,
) -> list[tuple[float, int, int]]:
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


def _finalize_class(stats: dict[str, Any]) -> dict[str, Any]:
    gt_count = int(stats["gt_count"])
    pred_count = int(stats["pred_count"])
    tp, fp, fn = int(stats["tp"]), int(stats["fp"]), int(stats["fn"])
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    if gt_count == 0:
        f1 = None
    else:
        precision_value = precision if precision is not None else 0.0
        recall_value = recall if recall is not None else 0.0
        f1 = (
            2 * precision_value * recall_value / (precision_value + recall_value)
            if (precision_value + recall_value) > 0
            else 0.0
        )
    mean_iou = stats["iou_sum"] / tp if tp > 0 else None
    return {
        "gt_count": gt_count,
        "pred_count": pred_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": mean_iou,
        "duplicates": int(stats["duplicates"]),
        "wrong_class": int(stats["wrong_class"]),
        "hallucinated": int(stats["hallucinated"]),
    }


def _finalize_overall(by_class: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(by_class.values())
    gt_count = sum(row["gt_count"] for row in rows)
    pred_count = sum(row["pred_count"] for row in rows)
    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    matched_ious = [row["mean_iou"] * row["tp"] for row in rows if row["mean_iou"] is not None]
    return {
        "gt_count": gt_count,
        "pred_count": pred_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": (sum(matched_ious) / tp) if tp > 0 else 0.0,
        "duplicates": sum(row["duplicates"] for row in rows),
        "wrong_class": sum(row["wrong_class"] for row in rows),
        "hallucinated": sum(row["hallucinated"] for row in rows),
    }


def _score_items(
    poster: str,
    gt_items: Sequence[dict[str, Any]],
    pred_items: Sequence[dict[str, Any]],
    classes: Sequence[str],
    stats_by_class: dict[str, dict[str, Any]],
    matched_out: list[dict[str, Any]],
    missed_out: list[dict[str, Any]],
    extra_out: list[dict[str, Any]],
    threshold: float,
) -> None:
    for class_name in classes:
        stats = stats_by_class[class_name]
        gt_cls = [item for item in gt_items if item["class_name"] == class_name]
        pred_cls = [item for item in pred_items if item["class_name"] == class_name]
        stats["gt_count"] += len(gt_cls)
        stats["pred_count"] += len(pred_cls)
        pairs = _match_pairs(gt_cls, pred_cls, threshold)
        matched_gt = {gi for _, gi, _ in pairs}
        matched_pred = {pi for _, _, pi in pairs}
        for iou, gi, pi in pairs:
            gt_item = gt_cls[gi]
            pred_item = pred_cls[pi]
            stats["tp"] += 1
            stats["iou_sum"] += iou
            matched_out.append({
                "poster": poster,
                "class_name": class_name,
                "gt": gt_item,
                "pred": pred_item,
                "iou": iou,
            })
        for gi, gt_item in enumerate(gt_cls):
            if gi in matched_gt:
                continue
            stats["fn"] += 1
            missed_out.append({"poster": poster, **gt_item})
        for pi, pred_item in enumerate(pred_cls):
            if pi in matched_pred:
                continue
            stats["fp"] += 1
            same_class_iou = max(
                (iou_xyxy(gt_item["box"], pred_item["box"]) for gt_item in gt_cls),
                default=0.0,
            )
            if same_class_iou >= threshold:
                reason = "duplicate"
                stats["duplicates"] += 1
                matched_class = class_name
            else:
                best_iou = 0.0
                matched_class = None
                for gt_item in gt_items:
                    iou = iou_xyxy(gt_item["box"], pred_item["box"])
                    if iou > best_iou:
                        best_iou = iou
                        matched_class = gt_item["class_name"]
                if best_iou >= threshold:
                    reason = "wrong_class"
                    stats["wrong_class"] += 1
                else:
                    reason = "hallucinated"
                    stats["hallucinated"] += 1
                    matched_class = None
                extra_reason_best_iou = best_iou
            if same_class_iou >= threshold:
                extra_reason_best_iou = same_class_iou
            extra_out.append({
                "poster": poster,
                **pred_item,
                "reason": reason,
                "best_iou": extra_reason_best_iou,
                "matched_class": matched_class,
            })


def score_predictions(
    poster_gt: dict[str, Any],
    predictions: dict[str, Any],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Score pipeline analyses against full-poster GT in poster coordinates."""
    threshold = float(iou_threshold)
    stage1_stats = {name: _empty_stats() for name in schema.STAGE1_CLASSES}
    stage2_stats = {name: _empty_stats() for name in schema.STAGE2_CLASSES}
    stage1_matched: list[dict[str, Any]] = []
    stage1_missed: list[dict[str, Any]] = []
    stage1_extra: list[dict[str, Any]] = []
    stage2_matched: list[dict[str, Any]] = []
    stage2_missed: list[dict[str, Any]] = []
    stage2_extra: list[dict[str, Any]] = []
    text_count = text_matched = 0
    text_sim_sum = text_tf1_sum = 0.0
    text_mismatches: list[dict[str, Any]] = []
    text_class_stats: dict[str, dict[str, Any]] = {}
    predicted_cards_scored = 0
    gt_elements_total = 0
    annotated_crops_total = 0

    for poster, poster_data in sorted((poster_gt.get("posters") or {}).items()):
        analysis = predictions.get(poster) or {}
        gt_elements = list(poster_data.get("elements") or [])
        gt_elements_total += len(gt_elements)
        annotated_cards = list(poster_data.get("annotated_cards") or [])
        annotated_crops_total += len(annotated_cards)

        # --- Stage 1: card/header/footer detection in poster coordinates ---
        pred_stage1: list[dict[str, Any]] = []
        cards = list(analysis.get("cards") or [])
        for card in cards:
            box = card.get("card_box") or card.get("box")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                pred_stage1.append({"class_name": "product_card", "box": list(box)})
        for key, class_name in (("headers", "header_banner"), ("footers", "footer_info")):
            for item in analysis.get(key) or []:
                box = item.get("box")
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    pred_stage1.append({"class_name": class_name, "box": list(box)})
        _score_items(
            poster,
            poster_data.get("stage1_elements") or [],
            pred_stage1,
            schema.STAGE1_CLASSES,
            stage1_stats,
            stage1_matched,
            stage1_missed,
            stage1_extra,
            threshold,
        )

        # --- Stage 2: only predictions inside predicted cards matched to annotated crops ---
        card_candidates: list[tuple[float, int, int]] = []
        for card_index, card in enumerate(cards):
            card_box = card.get("card_box") or card.get("box")
            if not isinstance(card_box, (list, tuple)) or len(card_box) != 4:
                continue
            for ann_index, annotated in enumerate(annotated_cards):
                iou = iou_xyxy(card_box, annotated["box"])
                if iou >= threshold:
                    card_candidates.append((iou, card_index, ann_index))
        card_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        used_cards: set[int] = set()
        used_annotated: set[int] = set()
        pred_stage2: list[dict[str, Any]] = []
        for _iou, card_index, ann_index in card_candidates:
            if card_index in used_cards or ann_index in used_annotated:
                continue
            used_cards.add(card_index)
            used_annotated.add(ann_index)
            predicted_cards_scored += 1
            crop = annotated_cards[ann_index]["crop"]
            card = cards[card_index]
            card_box = list(card.get("card_box") or card.get("box"))
            for element in card.get("elements") or []:
                class_name = normalize_class_name(element.get("class_name"))
                if class_name not in schema.STAGE2_CLASSES:
                    continue
                box = element.get("box")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = (float(value) for value in box)
                pred_stage2.append({
                    "poster": poster,
                    "crop": crop,
                    "class_name": class_name,
                    "box": [
                        card_box[0] + x1,
                        card_box[1] + y1,
                        card_box[0] + x2,
                        card_box[1] + y2,
                    ],
                    "crop_box": [x1, y1, x2, y2],
                    "text": str(element.get("text") or ""),
                    "confidence": element.get("confidence"),
                })
        before_matched = len(stage2_matched)
        _score_items(
            poster,
            gt_elements,
            pred_stage2,
            schema.STAGE2_CLASSES,
            stage2_stats,
            stage2_matched,
            stage2_missed,
            stage2_extra,
            threshold,
        )
        for record in stage2_matched[before_matched:]:
            gt_item = record["gt"]
            pred_item = record["pred"]
            class_name = record["class_name"]
            gt_text = str(gt_item.get("text") or "")
            pred_text = str(pred_item.get("text") or "")
            record["gt_box"] = list(gt_item["box"])
            record["pred_box"] = list(pred_item["box"])
            record["gt_text"] = gt_text
            record["text"] = pred_text
            if gt_text.strip():
                scored = ocr_bench.score_element(class_name, gt_text, pred_text)
                text_count += 1
                text_sim_sum += scored["char_similarity"]
                text_tf1_sum += scored["token_f1"]
                stats = text_class_stats.setdefault(class_name, {
                    "count": 0,
                    "matched": 0,
                    "char_similarity_sum": 0.0,
                    "token_f1_sum": 0.0,
                })
                stats["count"] += 1
                stats["matched"] += int(scored["matched"])
                stats["char_similarity_sum"] += scored["char_similarity"]
                stats["token_f1_sum"] += scored["token_f1"]
                if scored["matched"]:
                    text_matched += 1
                else:
                    mismatch = {
                        "poster": poster,
                        "crop": gt_item.get("crop"),
                        "class_name": class_name,
                        "box": list(pred_item["box"]),
                        "gt": gt_text,
                        "pred": pred_text,
                        "char_similarity": scored["char_similarity"],
                        "token_f1": scored["token_f1"],
                    }
                    if class_name in ocr_bench.PRICE_CLASSES:
                        mismatch["gt_price"] = scored.get("gt_price")
                        mismatch["pred_price"] = scored.get("pred_price")
                    text_mismatches.append(mismatch)
            # Simplify matched record for JSON output.
            record["gt"] = {
                "id": gt_item.get("id"),
                "crop": gt_item.get("crop"),
                "box": list(gt_item["box"]),
                "text": gt_text,
            }
            record["pred"] = {
                "crop": pred_item.get("crop"),
                "box": list(pred_item["box"]),
                "text": pred_text,
                "confidence": pred_item.get("confidence"),
            }

    stage1_by_class = {
        name: _finalize_class(stage1_stats[name]) for name in schema.STAGE1_CLASSES
    }
    stage2_by_class = {
        name: _finalize_class(stage2_stats[name]) for name in schema.STAGE2_CLASSES
    }
    text_accuracy = (text_matched / text_count) if text_count > 0 else None
    text_by_class = {
        name: {
            "count": stats["count"],
            "matched": stats["matched"],
            "accuracy": stats["matched"] / stats["count"] if stats["count"] else None,
            "mean_char_similarity": stats["char_similarity_sum"] / stats["count"] if stats["count"] else None,
            "mean_token_f1": stats["token_f1_sum"] / stats["count"] if stats["count"] else None,
        }
        for name, stats in sorted(text_class_stats.items())
    }
    text_block = {
        "count": text_count,
        "matched": text_matched,
        "accuracy": text_accuracy,
        "mean_char_similarity": (text_sim_sum / text_count) if text_count > 0 else None,
        "mean_token_f1": (text_tf1_sum / text_count) if text_count > 0 else None,
        "by_class": text_by_class,
        "mismatches": text_mismatches,
    }
    return {
        "iou_threshold": threshold,
        "stage1": {
            "overall": _finalize_overall(stage1_by_class),
            "by_class": stage1_by_class,
            "matched": stage1_matched,
            "missed": stage1_missed,
            "extra": stage1_extra,
        },
        "stage2": {
            "overall": _finalize_overall(stage2_by_class),
            "by_class": stage2_by_class,
            "matched": stage2_matched,
            "missed": stage2_missed,
            "extra": stage2_extra,
            "text": text_block,
        },
        "counts": {
            "posters": len(poster_gt.get("posters") or {}),
            "annotated_crops": annotated_crops_total,
            "predicted_cards_scored": predicted_cards_scored,
            "gt_stage2_elements": gt_elements_total,
        },
    }


def _load_predictions_payload(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        predictions: dict[str, Any] = {}
        for item in payload:
            if not isinstance(item, dict):
                continue
            image = str(item.get("image") or "")
            analysis = item.get("analysis")
            if image and isinstance(analysis, dict):
                predictions[Path(image).stem] = analysis
        return predictions
    if isinstance(payload, dict):
        return payload
    raise ValueError("Format prediksi tidak dikenal")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="JSON prediksi pipeline")
    parser.add_argument("--stage1-root", type=Path, required=True)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--posters", default=None, help="Daftar poster dipisah koma")
    parser.add_argument("--text-gt", type=Path, default=None)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    posters = [part.strip() for part in (args.posters or "").split(",") if part.strip()] or None
    gt = build_poster_ground_truth(
        args.stage1_root,
        args.stage2_dir,
        split=args.split,
        posters=posters,
        text_gt=args.text_gt,
    )
    predictions = _load_predictions_payload(args.pred)
    result = score_predictions(gt, predictions, iou_threshold=args.iou)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
