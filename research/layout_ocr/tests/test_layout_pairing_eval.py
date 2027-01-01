from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from research.layout_ocr import pairing_eval


def _element(class_name, box, text):
    return {"class_name": class_name, "box": list(box), "text": text}


def test_extract_pipeline_pairs_requires_product_text_and_promo_price():
    analysis = {
        "cards": [
            {
                "card_box": [100, 200, 200, 300],
                "elements": [
                    _element("product_name", [10, 10, 80, 20], "FILMA Minyak 2L"),
                    _element("normal_price", [10, 30, 60, 39], "43.700"),
                    _element("promo_price", [10, 40, 60, 55], "Rp 41.500"),
                ],
            },
            {
                "card_box": [0, 100, 100, 200],
                "elements": [
                    _element("product_name", [10, 110, 80, 120], "Tanpa Harga"),
                    _element("promo_price", [10, 140, 60, 155], "Rp/pck"),
                ],
            },
            {
                "card_box": [0, 200, 100, 300],
                "elements": [
                    _element("product_name", [10, 210, 80, 220], ""),
                    _element("promo_price", [10, 240, 60, 255], "10.000"),
                ],
            },
        ]
    }
    assert pairing_eval.extract_pipeline_pairs(analysis) == [
        {
            "product": "FILMA Minyak 2L",
            "promo_price": 41500,
            "normal_price": 43700,
            "product_boxes": [[110, 210, 180, 220]],
            "price_box": [110, 240, 160, 255],
            "card_box": [100, 200, 200, 300],
        }
    ]


def _poster_gt():
    return {
        "posters": {
            "p1": {
                "image": "/tmp/p1.jpg",
                "width": 200,
                "height": 100,
                "annotated_cards": [{"crop": "p1__card_01", "box": [0, 0, 100, 100]}],
                "elements": [
                    {
                        "crop": "p1__card_01",
                        "class_name": "product_name",
                        "box": [10, 10, 80, 20],
                        "text": "",
                    },
                    {
                        "crop": "p1__card_01",
                        "class_name": "normal_price",
                        "box": [10, 30, 60, 39],
                        "text": "",
                    },
                    {
                        "crop": "p1__card_01",
                        "class_name": "promo_price",
                        "box": [10, 40, 60, 55],
                        "text": "",
                    },
                ],
            },
            "p2": {
                "image": "/tmp/p2.jpg",
                "width": 200,
                "height": 100,
                "annotated_cards": [
                    {"crop": "p2__card_01", "box": [100, 0, 200, 100]},
                    {"crop": "p2__card_02", "box": [0, 0, 100, 100]},
                ],
                "elements": [
                    {
                        "crop": "p2__card_01",
                        "class_name": "product_name",
                        "box": [110, 10, 180, 20],
                        "text": "",
                    },
                    {
                        "crop": "p2__card_01",
                        "class_name": "promo_price",
                        "box": [110, 40, 160, 55],
                        "text": "",
                    },
                    {
                        "crop": "p2__card_02",
                        "class_name": "product_name",
                        "box": [10, 10, 80, 20],
                        "text": "",
                    },
                ],
            },
        }
    }


def test_build_pair_ground_truth_requires_product_and_price_in_same_crop():
    pairs = pairing_eval.build_pair_ground_truth(_poster_gt())
    assert sorted(pairs) == ["p1", "p2"]
    assert len(pairs["p1"]) == 1
    assert pairs["p1"][0]["crop"] == "p1__card_01"
    assert pairs["p1"][0]["product_boxes"] == [[10, 10, 80, 20]]
    assert pairs["p1"][0]["price_boxes"] == [[10, 40, 60, 55]]
    assert len(pairs["p2"]) == 1
    assert pairs["p2"][0]["crop"] == "p2__card_01"


def test_score_pipeline_pairs_matches_with_iou_and_counts_fp_fn():
    poster_gt = _poster_gt()
    matching_predictions = {
        "p1": {
            "cards": [
                {
                    "card_box": [1, 1, 100, 100],
                    "elements": [
                        _element("product_name", [11, 9, 79, 19], "FILMA"),
                        _element("promo_price", [9, 41, 59, 54], "Rp 41.500"),
                    ],
                },
                {
                    "card_box": [150, 0, 250, 100],
                    "elements": [
                        _element("product_name", [10, 10, 80, 20], "KARTU LAIN"),
                        _element("promo_price", [10, 40, 60, 55], "Rp 9.999"),
                    ],
                },
            ]
        },
        "p2": {
            "cards": [
                {
                    "card_box": [101, 1, 200, 100],
                    "elements": [
                        _element("product_name", [11, 9, 79, 19], "AQUA"),
                        _element("promo_price", [9, 41, 59, 54], "Rp 2.500"),
                    ],
                }
            ]
        },
    }
    score = pairing_eval.score_pipeline_pairs(poster_gt, matching_predictions)
    assert score["gt_pairs"] == 2
    assert score["pred_pairs"] == 2
    assert score["tp"] == 2
    assert score["fp"] == 0
    assert score["fn"] == 0
    assert score["precision"] == 1.0
    assert score["recall"] == 1.0
    assert score["f1"] == 1.0
    assert score["by_poster"]["p1"]["tp"] == 1
    assert score["ignored_pred_pairs"] == 1

    # Product box matches but price box is far from the annotated price box.
    wrong_predictions = {
        "p1": {
            "cards": [
                {
                    "card_box": [0, 0, 100, 100],
                    "elements": [
                        _element("product_name", [12, 10, 80, 20], "FILMA"),
                        _element("promo_price", [10, 80, 60, 95], "Rp 41.500"),
                    ],
                }
            ]
        }
    }
    wrong = pairing_eval.score_pair_lists(
        poster_gt,
        {"p1": pairing_eval.extract_pipeline_pairs(wrong_predictions["p1"])},
    )
    assert wrong["tp"] == 0
    assert wrong["fp"] == 1
    assert wrong["fn"] == 2
    assert wrong["precision"] == 0.0
    assert wrong["recall"] == 0.0


def test_score_pair_lists_rejects_when_box_iou_below_threshold():
    poster_gt = _poster_gt()
    pairs = {
        "p1": [
            {
                "product": "FILMA",
                "promo_price": 41500,
                "normal_price": None,
                "product_boxes": [[10, 10, 80, 20]],
                "price_box": [10, 56, 60, 70],  # IoU with [10,40,60,55] = ~0.55? below/above check
                "card_box": [0, 0, 100, 100],
            }
        ]
    }
    score = pairing_eval.score_pair_lists(poster_gt, pairs, iou_threshold=0.9)
    assert score["tp"] == 0
    assert score["fp"] == 1
    assert score["fn"] == 2


def test_score_pair_lists_accepts_line_inside_multiline_product_box():
    poster_gt = {
        "posters": {
            "p1": {
                "annotated_cards": [{"crop": "p1__card_01", "box": [0, 0, 100, 100]}],
                "elements": [
                    {"crop": "p1__card_01", "class_name": "product_name", "box": [10, 10, 80, 40], "text": ""},
                    {"crop": "p1__card_01", "class_name": "promo_price", "box": [10, 50, 60, 65], "text": ""},
                ],
            }
        }
    }
    pairs = {
        "p1": [
            {
                "product": "SUSU UHT",
                "promo_price": 15000,
                "normal_price": None,
                "product_boxes": [[12, 24, 78, 38]],
                "price_box": [10, 50, 60, 65],
                "card_box": [],
            }
        ]
    }
    score = pairing_eval.score_pair_lists(poster_gt, pairs)
    assert score["tp"] == 1
    assert score["fp"] == 0
    assert score["fn"] == 0


def test_score_pair_lists_scopes_baseline_pairs_by_price_center():
    poster_gt = _poster_gt()
    pairs = {
        "p1": [
            {
                "product": "FILMA",
                "promo_price": 41500,
                "normal_price": None,
                "product_boxes": [[10, 10, 80, 20]],
                "price_box": [10, 40, 60, 55],
                "card_box": [],
            },
            {
                "product": "KARTU LAIN",
                "promo_price": 9999,
                "normal_price": None,
                "product_boxes": [[150, 10, 180, 20]],
                "price_box": [150, 40, 190, 55],
                "card_box": [],
            },
        ]
    }
    score = pairing_eval.score_pair_lists(poster_gt, pairs)
    assert score["pred_pairs"] == 1
    assert score["tp"] == 1
    assert score["fp"] == 0
    assert score["fn"] == 1
    assert score["ignored_pred_pairs"] == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rp 15.000", 15000),
        ("Rp15.000", 15000),
        ("15.000", 15000),
        ("HEMAI 20%", None),
        ("HEMAT 20%", None),
        ("200 ml", None),
        ("2 pcs", None),
        ("GRATIS 1", None),
    ],
)
def test_price_value_from_line_filters_units_and_percent(text, expected):
    assert pairing_eval.price_value_from_line(text) == expected


def test_proximity_baseline_pairs_nearest_product_above():
    lines = [
        {"text": "INDOMIE GORENG", "box": [20, 100, 160, 120]},
        {"text": "Rp 3.500", "box": [20, 130, 100, 148]},
        {"text": "AQUA 600ML", "box": [220, 100, 360, 120]},
        {"text": "Rp 2.500", "box": [220, 130, 300, 148]},
        {"text": "HEMAT 20%", "box": [20, 200, 100, 215]},
    ]
    pairs = pairing_eval.proximity_baseline_pairs(lines, image_size=(400, 300))
    assert [(p["product"], p["promo_price"]) for p in pairs] == [
        ("INDOMIE GORENG", 3500),
        ("AQUA 600ML", 2500),
    ]
    assert pairs[0]["price_box"] == [20, 130, 100, 148]
    assert pairs[0]["product_boxes"] == [[20, 100, 160, 120]]


def test_proximity_baseline_can_pair_product_below_price():
    lines = [
        {"text": "Rp 5.990", "box": [20, 100, 100, 120]},
        {"text": "LENGKENG Bangkok", "box": [20, 128, 160, 150]},
    ]
    pairs = pairing_eval.proximity_baseline_pairs(lines, image_size=(400, 300))
    assert [(p["product"], p["promo_price"]) for p in pairs] == [
        ("LENGKENG Bangkok", 5990)
    ]


def test_proximity_baseline_skips_price_too_far_from_any_product():
    lines = [
        {"text": "INDOMIE GORENG", "box": [20, 10, 160, 30]},
        {"text": "Rp 3.500", "box": [20, 180, 100, 198]},
    ]
    pairs = pairing_eval.proximity_baseline_pairs(
        lines, image_size=(400, 200), max_distance_ratio=0.2
    )
    assert pairs == []


def test_extract_ocr_lines_converts_quad_boxes_and_drops_blank_text():
    result = SimpleNamespace(
        txts=["Rp 15.000", "  ", "INDOMIE"],
        boxes=[
            [[0, 10], [80, 10], [80, 30], [0, 30]],
            [[0, 0], [5, 0], [5, 5], [0, 5]],
            [[0, 0], [50, 0], [50, 8], [0, 8]],
        ],
    )
    assert pairing_eval.extract_ocr_lines(result) == [
        {"text": "Rp 15.000", "box": [0.0, 10.0, 80.0, 30.0]},
        {"text": "INDOMIE", "box": [0.0, 0.0, 50.0, 8.0]},
    ]


def test_cli_baseline_mode_writes_score(monkeypatch, tmp_path):
    poster_gt = _poster_gt()
    monkeypatch.setattr(
        pairing_eval.e2e_eval,
        "build_poster_ground_truth",
        lambda *args, **kwargs: poster_gt,
    )
    monkeypatch.setattr(
        pairing_eval,
        "baseline_pair_predictions",
        lambda gt, **kwargs: {
            "p1": [
                {
                    "product": "FILMA",
                    "promo_price": 41500,
                    "normal_price": None,
                    "product_boxes": [[10, 10, 80, 20]],
                    "price_box": [10, 40, 60, 55],
                    "card_box": [],
                }
            ],
            "p2": [],
        },
    )
    out = tmp_path / "pairing_baseline.json"
    rc = pairing_eval.main([
        "--baseline",
        "--stage1-root",
        str(tmp_path),
        "--stage2-dir",
        str(tmp_path),
        "--out",
        str(out),
    ])
    assert rc == 0
    score = json.loads(out.read_text(encoding="utf-8"))
    assert score["gt_pairs"] == 2
    assert score["tp"] == 1
    assert score["fn"] == 1


def test_baseline_pair_predictions_uses_injected_line_extractor():
    poster_gt = {
        "posters": {
            "p1": {"image": "/fake/p1.jpg", "width": 400, "height": 300},
            "p2": {"image": "/fake/p2.jpg", "width": 400, "height": 300},
        }
    }

    def fake_lines(image_path, width, height):
        return [
            {"text": "INDOMIE GORENG", "box": [20, 100, 160, 120]},
            {"text": "Rp 3.500", "box": [20, 130, 100, 148]},
        ]

    pairs = pairing_eval.baseline_pair_predictions(poster_gt, line_extractor=fake_lines)
    assert sorted(pairs) == ["p1", "p2"]
    assert pairs["p1"][0]["product"] == "INDOMIE GORENG"
    assert pairs["p1"][0]["promo_price"] == 3500
