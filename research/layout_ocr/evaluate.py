"""Pairing accuracy evaluation for hierarchical poster OCR research."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from .pipeline import parse_rupiah

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str | None) -> str:
    return " ".join(_TOKEN_RE.findall(str(text or "").casefold()))


def _first_parsed(texts: Iterable[str]) -> int | None:
    for text in texts or []:
        price = parse_rupiah(text)
        if price is not None:
            return price
    return None


def extract_pairs(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract product-promo-price pairs from an analyze_poster result."""
    pairs: list[dict[str, Any]] = []
    for card in analysis.get("cards") or []:
        fields = card.get("fields") or {}
        product_texts = [text for text in (fields.get("product_name") or []) if str(text or "").strip()]
        product = " ".join(str(text).strip() for text in product_texts).strip()
        if not product:
            continue
        promo_price = _first_parsed(fields.get("promo_price") or [])
        if promo_price is None:
            continue
        pairs.append({
            "product": product,
            "promo_price": promo_price,
            "normal_price": _first_parsed(fields.get("normal_price") or []),
        })
    return pairs


def product_matches(ground_truth_product: str, predicted_product: str) -> bool:
    """Match product names by normalized substring or GT token presence."""
    ground_truth = normalize_text(ground_truth_product)
    predicted = normalize_text(predicted_product)
    if not ground_truth or not predicted:
        return False
    if ground_truth in predicted:
        return True
    predicted_tokens = set(predicted.split())
    return any(len(token) >= 3 and token in predicted_tokens for token in ground_truth.split())


def score_pairs(
    predicted: Sequence[dict[str, Any]], ground_truth: Sequence[dict[str, Any]]
) -> dict[str, float | int]:
    """Score product-promo-price pairs by product match plus equal promo price."""
    matched_ground_truth: set[int] = set()
    true_positive = 0
    for prediction in predicted:
        promo_price = prediction.get("promo_price")
        for index, truth in enumerate(ground_truth):
            if index in matched_ground_truth:
                continue
            if truth.get("promo_price") != promo_price:
                continue
            if not product_matches(truth.get("product") or "", prediction.get("product") or ""):
                continue
            matched_ground_truth.add(index)
            true_positive += 1
            break
    false_positive = len(predicted) - true_positive
    false_negative = len(ground_truth) - true_positive
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(ground_truth) if ground_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="JSON list prediksi pasangan produk-harga")
    parser.add_argument("--gt", type=Path, required=True, help="JSON list ground-truth pasangan produk-harga")
    args = parser.parse_args(argv)
    predicted = json.loads(args.pred.read_text(encoding="utf-8"))
    ground_truth = json.loads(args.gt.read_text(encoding="utf-8"))
    print(json.dumps(score_pairs(predicted, ground_truth), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
