"""Product-promo-price pairing evaluation: pipeline vs pure OCR + proximity baseline."""
from __future__ import annotations

import argparse
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

from . import e2e_eval
from .annotation_bench import iou_xyxy
from .pipeline import parse_rupiah

DEFAULT_IOU_THRESHOLD = 0.5
DEFAULT_MAX_DISTANCE_RATIO = 0.3

_THOUSAND_RE = re.compile(r"\d{1,3}(?:\.\d{3})+")
_UNIT_AFTER_NUMBER_RE = re.compile(
    r"\d(?:[\d.,]*\d)?\s*(?:%|g|gr|gram|kg|ml|l|liter|pcs|pc|pack|sachet|lembar|sheet|box|botol|btl|kaleng|bungkus|pouch|tabung)\b",
    re.IGNORECASE,
)
_UNIT_LINE_RE = re.compile(
    r"^\s*\d+(?:[.,]\d+)?\s*(?:g|gr|gram|kg|ml|l|liter|pcs|pc|pack|sachet|lembar|sheet|box|botol|btl|kaleng|bungkus|pouch|tabung)\b",
    re.IGNORECASE,
)
_BADGE_WORD_RE = re.compile(
    r"\b(?:hemat|gratis|diskon|promo|potongan|cashback|bonus|beli|hanya|spesial)\b",
    re.IGNORECASE,
)


def _valid_box(box: Any) -> bool:
    return isinstance(box, (list, tuple)) and len(box) == 4


def _box(box: Any) -> list[float]:
    return [float(value) for value in box]


def _price_line_value(text: str) -> int | None:
    raw = str(text or "").strip()
    if not raw or "%" in raw:
        return None
    lowered = raw.casefold()
    has_currency = "rp" in lowered
    if not has_currency:
        if _UNIT_AFTER_NUMBER_RE.search(raw) or _UNIT_LINE_RE.match(raw):
            return None
        if not _THOUSAND_RE.search(raw) and not re.search(r"\b\d{4,}\b", raw):
            return None
    value = parse_rupiah(raw)
    if value is None or value < 100:
        return None
    return value


def _shift_box(box: Any, dx: float, dy: float) -> list[float]:
    x1, y1, x2, y2 = _box(box)
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]


def extract_pipeline_pairs(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract product-promo-price pairs in poster coordinates from an analysis.

    Stage-2 element boxes are crop-local; they are translated by the card origin.
    """
    pairs: list[dict[str, Any]] = []
    for card in analysis.get("cards") or []:
        elements = card.get("elements") or []
        card_box = card.get("card_box") or card.get("box")
        if not _valid_box(card_box):
            continue
        card_box_values = _box(card_box)
        dx, dy = card_box_values[0], card_box_values[1]
        product_texts: list[str] = []
        product_boxes: list[list[float]] = []
        for element in elements:
            if element.get("class_name") != "product_name":
                continue
            text = str(element.get("text") or "").strip()
            box = element.get("box")
            if text and _valid_box(box):
                product_texts.append(text)
                product_boxes.append(_shift_box(box, dx, dy))
        if not product_texts:
            continue
        promo_price = None
        promo_box = None
        normal_price = None
        for element in elements:
            text = str(element.get("text") or "").strip()
            if not text:
                continue
            class_name = element.get("class_name")
            if class_name == "promo_price" and promo_price is None:
                value = parse_rupiah(text)
                box = element.get("box")
                if value is not None and _valid_box(box):
                    promo_price = value
                    promo_box = _shift_box(box, dx, dy)
            elif class_name == "normal_price" and normal_price is None:
                value = parse_rupiah(text)
                if value is not None:
                    normal_price = value
        if promo_price is None or promo_box is None:
            continue
        pairs.append({
            "product": " ".join(product_texts).strip(),
            "promo_price": promo_price,
            "normal_price": normal_price,
            "product_boxes": product_boxes,
            "price_box": promo_box,
            "card_box": card_box_values,
        })
    return pairs


def build_pair_ground_truth(poster_gt: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Build one structural GT pair per annotated card with product_name and promo_price."""
    result: dict[str, list[dict[str, Any]]] = {}
    for poster, poster_data in sorted((poster_gt.get("posters") or {}).items()):
        elements_by_crop: dict[str, list[dict[str, Any]]] = {}
        for element in poster_data.get("elements") or []:
            crop = str(element.get("crop") or "")
            if crop:
                elements_by_crop.setdefault(crop, []).append(element)
        pairs: list[dict[str, Any]] = []
        for card in poster_data.get("annotated_cards") or []:
            crop = str(card.get("crop") or "")
            elements = elements_by_crop.get(crop, [])
            product_boxes = [
                _box(element.get("box"))
                for element in elements
                if element.get("class_name") == "product_name" and _valid_box(element.get("box"))
            ]
            price_boxes = [
                _box(element.get("box"))
                for element in elements
                if element.get("class_name") == "promo_price" and _valid_box(element.get("box"))
            ]
            if not product_boxes or not price_boxes:
                continue
            card_box = card.get("box")
            pairs.append({
                "crop": crop,
                "card_box": _box(card_box) if _valid_box(card_box) else [],
                "product_boxes": product_boxes,
                "price_boxes": price_boxes,
            })
        result[poster] = pairs
    return result


def _pair_metrics(gt_pairs: int, pred_pairs: int, tp: int) -> dict[str, Any]:
    fp = pred_pairs - tp
    fn = gt_pairs - tp
    precision = tp / pred_pairs if pred_pairs else 0.0
    recall = tp / gt_pairs if gt_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "gt_pairs": gt_pairs,
        "pred_pairs": pred_pairs,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _point_in_box(point: tuple[float, float], box: Sequence[float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def _area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = (float(value) for value in box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_matches(pred_box: Sequence[float], gt_box: Sequence[float], threshold: float) -> bool:
    """Match an element box by IoU or as a smaller sub-box inside the GT box.

    OCR text lines are line-tight while annotated product names may span
    multiple lines; a line box fully inside the GT product box is a match.
    """
    if iou_xyxy(pred_box, gt_box) >= threshold:
        return True
    pred_area = _area(pred_box)
    gt_area = _area(gt_box)
    if pred_area <= 0 or gt_area <= 0 or pred_area > gt_area:
        return False
    center = _line_center(pred_box)
    return _point_in_box(center, gt_box)


def _pair_in_scope(
    pair: dict[str, Any],
    annotated_cards: Sequence[dict[str, Any]],
    threshold: float,
) -> bool:
    """Decide whether a predicted pair lies in the annotated evaluation cards.

    Pipeline pairs carry a card_box and must match an annotated card box by IoU.
    Baseline pairs have no card_box; they are scoped by the price box center.
    """
    if not annotated_cards:
        return True
    card_box = pair.get("card_box")
    if _valid_box(card_box):
        return max(
            (
                iou_xyxy(card_box, card.get("box"))
                for card in annotated_cards
                if _valid_box(card.get("box"))
            ),
            default=0.0,
        ) >= threshold
    price_box = pair.get("price_box")
    if not _valid_box(price_box):
        return False
    center = _line_center(price_box)
    return any(
        _point_in_box(center, card["box"])
        for card in annotated_cards
        if _valid_box(card.get("box"))
    )


def score_pair_lists(
    poster_gt: dict[str, Any],
    pairs_by_poster: dict[str, Sequence[dict[str, Any]]],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, Any]:
    """Score predicted pairs against structural GT pairs via product+price box IoU."""
    threshold = float(iou_threshold)
    gt_by_poster = build_pair_ground_truth(poster_gt)
    posters = sorted(set(gt_by_poster) | set(pairs_by_poster or {}))
    by_poster: dict[str, Any] = {}
    missed: list[dict[str, Any]] = []
    extra: list[dict[str, Any]] = []
    totals = {"gt": 0, "pred": 0, "tp": 0, "ignored": 0}
    poster_data_map = poster_gt.get("posters") or {}
    for poster in posters:
        gt_pairs = list(gt_by_poster.get(poster, []))
        raw_pred_pairs = list((pairs_by_poster or {}).get(poster, []))
        annotated_cards = (poster_data_map.get(poster) or {}).get("annotated_cards") or []
        pred_pairs = [
            pair for pair in raw_pred_pairs
            if _pair_in_scope(pair, annotated_cards, threshold)
        ]
        ignored_pred_pairs = len(raw_pred_pairs) - len(pred_pairs)
        totals["ignored"] += ignored_pred_pairs
        candidates: list[tuple[float, int, int]] = []
        for gi, gt_pair in enumerate(gt_pairs):
            for pi, pred_pair in enumerate(pred_pairs):
                price_box = pred_pair.get("price_box")
                product_boxes = pred_pair.get("product_boxes") or []
                if not _valid_box(price_box) or not product_boxes:
                    continue
                if not any(
                    _box_matches(price_box, gt_box, threshold)
                    for gt_box in gt_pair["price_boxes"]
                ):
                    continue
                if not any(
                    _box_matches(pred_box, gt_box, threshold)
                    for pred_box in product_boxes
                    if _valid_box(pred_box)
                    for gt_box in gt_pair["product_boxes"]
                ):
                    continue
                price_iou = max(
                    (iou_xyxy(price_box, gt_box) for gt_box in gt_pair["price_boxes"]),
                    default=0.0,
                )
                product_iou = max(
                    (
                        iou_xyxy(pred_box, gt_box)
                        for pred_box in product_boxes
                        if _valid_box(pred_box)
                        for gt_box in gt_pair["product_boxes"]
                    ),
                    default=0.0,
                )
                candidates.append((price_iou + product_iou, gi, pi))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        used_gt: set[int] = set()
        used_pred: set[int] = set()
        for _score, gi, pi in candidates:
            if gi in used_gt or pi in used_pred:
                continue
            used_gt.add(gi)
            used_pred.add(pi)
        tp = len(used_gt)
        metrics = _pair_metrics(len(gt_pairs), len(pred_pairs), tp)
        metrics["ignored_pred_pairs"] = ignored_pred_pairs
        by_poster[poster] = metrics
        totals["gt"] += len(gt_pairs)
        totals["pred"] += len(pred_pairs)
        totals["tp"] += tp
        for gi, gt_pair in enumerate(gt_pairs):
            if gi not in used_gt:
                missed.append({"poster": poster, "crop": gt_pair["crop"], "product_boxes": gt_pair["product_boxes"], "price_boxes": gt_pair["price_boxes"]})
        for pi, pred_pair in enumerate(pred_pairs):
            if pi not in used_pred:
                extra.append({
                    "poster": poster,
                    "product": pred_pair.get("product"),
                    "promo_price": pred_pair.get("promo_price"),
                    "product_boxes": pred_pair.get("product_boxes") or [],
                    "price_box": pred_pair.get("price_box"),
                })
    overall = _pair_metrics(totals["gt"], totals["pred"], totals["tp"])
    return {
        "iou_threshold": threshold,
        "criterion": "product_and_price_box_match (iou>=threshold or predicted box inside GT)",
        "scope": "predictions matched to annotated cards (IoU>=threshold or price center inside)",
        "ignored_pred_pairs": totals["ignored"],
        **overall,
        "by_poster": by_poster,
        "missed": missed,
        "extra": extra,
    }


def score_pipeline_pairs(
    poster_gt: dict[str, Any],
    predictions: dict[str, Any],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, Any]:
    """Score pipeline analyses (same payload as e2e_eval predictions)."""
    posters = sorted(set(poster_gt.get("posters") or {}) | set(predictions or {}))
    pairs_by_poster = {
        poster: extract_pipeline_pairs((predictions or {}).get(poster) or {})
        for poster in posters
    }
    return score_pair_lists(poster_gt, pairs_by_poster, iou_threshold=iou_threshold)


def price_value_from_line(text: str) -> int | None:
    """Heuristic price detector for a full-poster OCR text line."""
    return _price_line_value(text)


def _line_center(box: Sequence[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def proximity_baseline_pairs(
    lines: Sequence[dict[str, Any]],
    *,
    image_size: tuple[int, int] | None = None,
    max_distance_ratio: float = DEFAULT_MAX_DISTANCE_RATIO,
) -> list[dict[str, Any]]:
    """Naive baseline: pair each OCR price line with the nearest non-price text."""
    normalized: list[dict[str, Any]] = []
    for line in lines or []:
        text = str(line.get("text") or "").strip()
        box = line.get("box")
        if not text or not _valid_box(box):
            continue
        normalized.append({"text": text, "box": _box(box)})
    price_rows: list[tuple[dict[str, Any], int]] = []
    product_rows: list[dict[str, Any]] = []
    for line in normalized:
        value = _price_line_value(line["text"])
        if value is not None:
            price_rows.append((line, value))
            continue
        text = line["text"]
        if _BADGE_WORD_RE.search(text) or _UNIT_LINE_RE.match(text):
            continue
        if len(re.findall(r"[A-Za-z]", text)) < 3:
            continue
        product_rows.append(line)
    max_distance = None
    if image_size is not None:
        max_distance = max(float(image_size[0]), float(image_size[1])) * float(max_distance_ratio)
    pairs: list[dict[str, Any]] = []
    for price_line, value in price_rows:
        price_cx, price_cy = _line_center(price_line["box"])
        best = None
        best_distance = None
        for product in product_rows:
            product_cx, product_cy = _line_center(product["box"])
            distance = math.hypot(price_cx - product_cx, price_cy - product_cy)
            if best_distance is None or distance < best_distance:
                best = product
                best_distance = distance
        if best is None or best_distance is None:
            continue
        if max_distance is not None and best_distance > max_distance:
            continue
        pairs.append({
            "product": best["text"],
            "promo_price": value,
            "normal_price": None,
            "product_boxes": [best["box"]],
            "price_box": price_line["box"],
            "card_box": [],
        })
    return pairs


def extract_ocr_lines(result: Any) -> list[dict[str, Any]]:
    """Convert a RapidOCR-style result object into text lines with xyxy boxes."""
    texts = getattr(result, "txts", None) or []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) != len(texts):
        return []
    lines: list[dict[str, Any]] = []
    for text, points in zip(texts, boxes):
        cleaned = str(text or "").strip()
        if not cleaned:
            continue
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        if not xs or not ys:
            continue
        lines.append({"text": cleaned, "box": [min(xs), min(ys), max(xs), max(ys)]})
    return lines


@lru_cache(maxsize=1)
def _default_ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def full_poster_ocr_lines(image: Any, engine: Any = None) -> list[dict[str, Any]]:
    """Run RapidOCR detection+recognition on a full poster image."""
    if isinstance(image, (str, Path)):
        from .run_pipeline import load_bgr

        image = load_bgr(image)
    prepared = image
    if getattr(image, "ndim", 0) == 3:
        from .pipeline import RapidOCRText

        prepared = RapidOCRText._to_image(image)
    if engine is None:
        engine = _default_ocr_engine()
    result = engine(prepared, use_det=True, use_cls=True, use_rec=True)
    return extract_ocr_lines(result)


def baseline_pair_predictions(
    poster_gt: dict[str, Any],
    *,
    line_extractor: Callable[[str, int, int], Sequence[dict[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Predict pairs per poster using full-poster OCR + proximity heuristic."""
    if line_extractor is None:
        line_extractor = lambda image_path, width, height: full_poster_ocr_lines(image_path)
    pairs_by_poster: dict[str, list[dict[str, Any]]] = {}
    for poster, data in sorted((poster_gt.get("posters") or {}).items()):
        width = int(data.get("width") or 0)
        height = int(data.get("height") or 0)
        lines = list(line_extractor(str(data.get("image") or ""), width, height) or [])
        image_size = (width, height) if width > 0 and height > 0 else None
        pairs_by_poster[poster] = proximity_baseline_pairs(lines, image_size=image_size)
    return pairs_by_poster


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
    parser.add_argument("--pred", type=Path, default=None, help="JSON prediksi pipeline")
    parser.add_argument("--baseline", action="store_true", help="Pakai baseline OCR penuh + proksimitas")
    parser.add_argument("--stage1-root", type=Path, required=True)
    parser.add_argument("--stage2-dir", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--posters", default=None, help="Daftar poster dipisah koma")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    posters = [part.strip() for part in (args.posters or "").split(",") if part.strip()] or None
    gt = e2e_eval.build_poster_ground_truth(
        args.stage1_root,
        args.stage2_dir,
        split=args.split,
        posters=posters,
    )
    if args.baseline:
        pairs_by_poster = baseline_pair_predictions(gt)
        result = score_pair_lists(gt, pairs_by_poster, iou_threshold=args.iou)
    else:
        if args.pred is None:
            parser.error("--pred wajib kecuali --baseline")
        predictions = _load_predictions_payload(args.pred)
        result = score_pipeline_pairs(gt, predictions, iou_threshold=args.iou)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
