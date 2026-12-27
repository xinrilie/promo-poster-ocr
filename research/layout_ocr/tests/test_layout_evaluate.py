from __future__ import annotations

import pytest

from research.layout_ocr import evaluate


def test_extract_pairs_reads_product_and_prices_from_fields():
    analysis = {
        "cards": [
            {
                "fields": {
                    "product_name": ["FILMA Minyak Goreng 2000ml"],
                    "normal_price": ["43.700"],
                    "promo_price": ["Rp 41.500"],
                }
            },
            {
                "fields": {
                    "product_name": ["GLAD2GLOW Moisturizer"],
                    "normal_price": [],
                    "promo_price": ["42.900"],
                }
            },
            {
                "fields": {
                    "product_name": ["Tanpa harga valid"],
                    "normal_price": [],
                    "promo_price": ["Rp/pck"],
                }
            },
            {
                "fields": {
                    "product_name": [],
                    "normal_price": ["10.000"],
                    "promo_price": ["Rp 8.000"],
                }
            },
        ]
    }
    assert evaluate.extract_pairs(analysis) == [
        {"product": "FILMA Minyak Goreng 2000ml", "promo_price": 41500, "normal_price": 43700},
        {"product": "GLAD2GLOW Moisturizer", "promo_price": 42900, "normal_price": None},
    ]


def test_score_pairs_counts_matches_by_product_and_promo_price():
    predicted = [
        {"product": "FILMA Minyak Goreng 2000ml", "promo_price": 41500, "normal_price": 43700},
        {"product": "Something Else", "promo_price": 12345, "normal_price": None},
        {"product": "GLAD2GLOW Moisturizer 30g", "promo_price": 42900, "normal_price": None},
    ]
    truth = [
        {"product": "FILMA", "promo_price": 41500, "normal_price": 43700},
        {"product": "GLAD2GLOW", "promo_price": 42900, "normal_price": 49900},
        {"product": "MAMA LEMON", "promo_price": 8900, "normal_price": 10600},
        {"product": "Something Else", "promo_price": 99999, "normal_price": None},
    ]
    score = evaluate.score_pairs(predicted, truth)
    assert score["tp"] == 2
    assert score["fp"] == 1
    assert score["fn"] == 2
    assert score["precision"] == pytest.approx(2 / 3)
    assert score["recall"] == pytest.approx(2 / 4)
    assert score["f1"] == pytest.approx(2 * (2 / 3) * (1 / 2) / (2 / 3 + 1 / 2))


def test_score_pairs_handles_empty_inputs():
    assert evaluate.score_pairs([], []) == {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
