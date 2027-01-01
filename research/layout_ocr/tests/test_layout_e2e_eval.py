from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from research.layout_ocr import e2e_eval, schema


def _write_card_label(path: Path, rows):
    lines = []
    for cls, cx, cy, bw, bh in rows:
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def test_derive_crop_roi_sorts_cards_and_applies_padding():
    boxes = [(10, 20, 110, 220), (0, 10, 60, 70)]
    assert e2e_eval.derive_crop_roi(boxes, 2, 150, 300, padding=0.1) == [0, 0, 120, 240]
    assert e2e_eval.derive_crop_roi(boxes, 1, 150, 300, padding=0.1) == [0, 4, 66, 76]
    with pytest.raises(ValueError, match="di luar rentang"):
        e2e_eval.derive_crop_roi(boxes, 3, 150, 300)


def test_build_poster_ground_truth_places_crop_labels_and_attaches_text(tmp_path):
    stage1 = tmp_path / "stage1"
    (stage1 / "images" / "val").mkdir(parents=True)
    (stage1 / "labels" / "val").mkdir(parents=True)
    Image.new("RGB", (200, 300), "white").save(stage1 / "images" / "val" / "poster1.png")

    # Two product cards plus one header: pixel boxes in poster coordinates.
    cards_px = [(10, 20, 90, 100), (100, 150, 180, 290)]
    header_px = (5, 2, 195, 18)
    lines = []
    W, H = 200, 300
    for cls, (x1, y1, x2, y2) in [(0, cards_px[0]), (0, cards_px[1]), (1, header_px)]:
        _, cx, cy, bw, bh = schema.box_to_yolo((x1, y1, x2, y2), W, H, cls)
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    (stage1 / "labels" / "val" / "poster1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stage2 = tmp_path / "stage2_grouped"
    lab_dir = stage2 / "labels" / "val"
    lab_dir.mkdir(parents=True)
    # Crop 1 ROI: (9, 19, 91, 101) -> 82x82; crop 2 ROI: (99, 148, 181, 292) -> 82x144.
    _write_card_label(lab_dir / "poster1__card_01.txt", [
        (0, 0.5, 0.5, 0.5, 0.1),   # product_name box [20,37,61,45] in crop -> poster
        (3, 0.5, 0.8, 0.8, 0.1),   # promo_price box
    ])
    _write_card_label(lab_dir / "poster1__card_02.txt", [
        (0, 0.5, 0.5, 0.5, 0.1),
    ])
    # Crop from a poster that is not in stage1 val must be ignored.
    _write_card_label(lab_dir / "otherposter__card_01.txt", [(0, 0.5, 0.5, 0.5, 0.1)])

    text_gt = [{
        "crop": "poster1__card_01",
        "class_name": "product_name",
        "box": [20, 37, 61, 45],
        "text": "INDOMIE Goreng",
    }]
    gt = e2e_eval.build_poster_ground_truth(
        stage1, stage2, split="val", text_gt=text_gt
    )
    assert list(gt["posters"]) == ["poster1"]
    poster = gt["posters"]["poster1"]
    assert (poster["width"], poster["height"]) == (200, 300)
    assert len(poster["stage1_elements"]) == 3
    assert [item["class_name"] for item in poster["stage1_elements"]].count("product_card") == 2
    rois = {item["crop"]: item["box"] for item in poster["annotated_cards"]}
    assert rois == {
        "poster1__card_01": [9, 19, 91, 101],
        "poster1__card_02": [99, 148, 181, 292],
    }
    by_crop: dict[str, list[dict]] = {}
    for element in poster["elements"]:
        by_crop.setdefault(element["crop"], []).append(element)
    first = sorted(by_crop["poster1__card_01"], key=lambda item: item["class_name"])
    assert [item["class_name"] for item in first] == ["product_name", "promo_price"]
    name = first[0]
    assert name["text"] == "INDOMIE Goreng"
    assert name["crop_box"] == [20, 37, 62, 45]
    assert name["box"] == [29, 56, 71, 64]  # ROI (9,19) + crop box
    assert first[1]["text"] == ""
    assert len(by_crop["poster1__card_02"]) == 1
    assert "otherposter__card_01" not in {e["crop"] for e in poster["elements"]}


def _manual_gt():
    return {
        "posters": {
            "p1": {
                "image": "p1.png",
                "width": 200,
                "height": 300,
                "stage1_elements": [
                    {"class_name": "product_card", "box": [10, 20, 90, 100]},
                    {"class_name": "product_card", "box": [100, 150, 180, 290]},
                ],
                "annotated_cards": [
                    {"crop": "p1__card_01", "box": [10, 20, 90, 100]},
                    {"crop": "p1__card_02", "box": [100, 150, 180, 290]},
                ],
                "elements": [
                    {
                        "id": "p1__card_01:0", "crop": "p1__card_01",
                        "class_name": "product_name",
                        "box": [12, 23, 38, 35], "crop_box": [2, 3, 28, 15],
                        "text": "INDOMIE",
                    },
                    {
                        "id": "p1__card_01:1", "crop": "p1__card_01",
                        "class_name": "promo_price",
                        "box": [20, 60, 80, 85], "crop_box": [10, 40, 70, 65],
                        "text": "Rp 3.500",
                    },
                    {
                        "id": "p1__card_02:0", "crop": "p1__card_02",
                        "class_name": "product_name",
                        "box": [110, 160, 140, 175], "crop_box": [10, 10, 40, 25],
                        "text": "",
                    },
                ],
            }
        }
    }


def _predictions_fixture():
    return {
        "p1": {
            "cards": [
                {
                    "card_box": [10, 20, 90, 100],
                    "card_confidence": 0.99,
                    "elements": [
                        {
                            "class_name": "product_name", "box": [2, 3, 28, 15],
                            "confidence": 0.9, "text": "INDOMIE",
                        },
                        {
                            "class_name": "promo_price", "box": [10, 40, 70, 65],
                            "confidence": 0.9, "text": "Rp 3500",
                        },
                        {
                            "class_name": "discount_badge", "box": [1, 1, 8, 8],
                            "confidence": 0.5, "text": "Diskon",
                        },
                    ],
                },
                {
                    "card_box": [100, 150, 180, 290],
                    "card_confidence": 0.95,
                    "elements": [],
                },
            ],
            "headers": [],
            "footers": [],
        }
    }


def test_score_predictions_stage1_stage2_and_text_accuracy():
    result = e2e_eval.score_predictions(_manual_gt(), _predictions_fixture(), iou_threshold=0.5)
    stage1 = result["stage1"]
    assert stage1["overall"]["gt_count"] == 2
    assert stage1["overall"]["pred_count"] == 2
    assert stage1["overall"]["tp"] == 2
    assert stage1["overall"]["fp"] == 0
    assert stage1["overall"]["fn"] == 0
    assert stage1["overall"]["f1"] == 1.0
    assert stage1["by_class"]["product_card"]["f1"] == 1.0
    assert stage1["by_class"]["header_banner"]["gt_count"] == 0
    assert stage1["by_class"]["header_banner"]["f1"] is None

    stage2 = result["stage2"]
    assert stage2["overall"]["gt_count"] == 3
    assert stage2["overall"]["pred_count"] == 3
    assert stage2["overall"]["tp"] == 2
    assert stage2["overall"]["fp"] == 1
    assert stage2["overall"]["fn"] == 1
    assert stage2["overall"]["precision"] == pytest.approx(2 / 3)
    assert stage2["overall"]["recall"] == pytest.approx(2 / 3)
    assert stage2["by_class"]["product_name"]["gt_count"] == 2
    assert stage2["by_class"]["product_name"]["tp"] == 1
    assert stage2["by_class"]["product_name"]["fn"] == 1
    assert stage2["by_class"]["product_name"]["f1"] == pytest.approx(2 / 3)
    assert stage2["by_class"]["promo_price"]["f1"] == 1.0
    assert stage2["by_class"]["discount_badge"]["gt_count"] == 0
    assert stage2["by_class"]["discount_badge"]["fp"] == 1
    assert stage2["by_class"]["discount_badge"]["f1"] is None
    assert stage2["by_class"]["unit_label"] == {
        "gt_count": 0, "pred_count": 0, "tp": 0, "fp": 0, "fn": 0,
        "precision": None, "recall": None, "f1": None, "mean_iou": None,
        "duplicates": 0, "wrong_class": 0, "hallucinated": 0,
    }
    assert stage2["text"]["count"] == 2
    assert stage2["text"]["matched"] == 2
    assert stage2["text"]["accuracy"] == 1.0
    assert stage2["text"]["by_class"]["product_name"]["accuracy"] == 1.0
    assert stage2["text"]["by_class"]["promo_price"]["accuracy"] == 1.0
    assert stage2["text"]["by_class"]["product_name"]["count"] == 1
    assert stage2["text"]["mismatches"] == []
    assert len(stage2["missed"]) == 1
    assert len(stage2["extra"]) == 1
    assert stage2["extra"][0]["class_name"] == "discount_badge"


def test_score_predictions_text_mismatch_and_missing_text_gt():
    gt = _manual_gt()
    gt["posters"]["p1"]["elements"] = [
        {
            "id": "p1__card_01:0", "crop": "p1__card_01",
            "class_name": "product_name",
            "box": [12, 23, 38, 35], "crop_box": [2, 3, 28, 15],
            "text": "INDOMIE GORENG",
        }
    ]
    preds = _predictions_fixture()
    preds["p1"]["cards"][0]["elements"] = [
        {"class_name": "product_name", "box": [2, 3, 28, 15], "confidence": 0.9, "text": "INDOMIE"}
    ]
    result = e2e_eval.score_predictions(gt, preds)
    assert result["stage2"]["text"]["count"] == 1
    assert result["stage2"]["text"]["matched"] == 0
    assert result["stage2"]["text"]["accuracy"] == 0.0
    assert result["stage2"]["text"]["by_class"]["product_name"]["accuracy"] == 0.0
    assert len(result["stage2"]["text"]["mismatches"]) == 1

    gt["posters"]["p1"]["elements"][0]["text"] = ""
    result2 = e2e_eval.score_predictions(gt, preds)
    assert result2["stage2"]["text"]["count"] == 0
    assert result2["stage2"]["text"]["matched"] == 0
    assert result2["stage2"]["text"]["accuracy"] is None
