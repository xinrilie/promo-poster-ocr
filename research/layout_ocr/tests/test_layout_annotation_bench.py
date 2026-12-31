from __future__ import annotations

import json

import pytest

from research.layout_ocr import annotation_bench


def _gt():
    return {
        "version": 1,
        "crops": [
            {
                "crop": "a",
                "width": 100,
                "height": 100,
                "elements": [
                    {"class_name": "product_name", "box": [10, 10, 50, 20], "text": "TRESEMME Shampoo"},
                    {"class_name": "promo_price", "box": [10, 30, 80, 60], "text": "Rp 31.900"},
                ],
            },
            {
                "crop": "b",
                "width": 100,
                "height": 100,
                "elements": [
                    {"class_name": "unit_label", "box": [0, 0, 20, 10], "text": "170ml"},
                    {"class_name": "product_image", "box": [30, 30, 80, 90], "text": ""},
                ],
            },
        ],
    }


def _preds(items):
    return {"annotator": "test", "predictions": items}


def test_iou_xyxy_exact_disjoint_and_partial():
    assert annotation_bench.iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert annotation_bench.iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert annotation_bench.iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_score_perfect_predictions_and_text_scoring():
    preds = _preds([
        {"crop": "a", "class_name": "product_name", "box": [10, 10, 50, 20], "text": "Tresemme Shampoo"},
        {"crop": "a", "class_name": "promo_price", "box": [10, 30, 80, 60], "text": "31.900"},
        {"crop": "b", "class_name": "unit_label", "box": [0, 0, 20, 10], "text": "170 g"},
        {"crop": "b", "class_name": "product_image", "box": [30, 30, 80, 90], "text": ""},
    ])
    result = annotation_bench.score_predictions(_gt(), preds)
    overall = result["overall"]
    assert overall["gt_count"] == 4
    assert overall["tp"] == 4
    assert overall["tp"] == 4 and overall["fp"] == 0 and overall["fn"] == 0
    assert overall["precision"] == 1.0
    assert overall["recall"] == 1.0
    assert overall["f1"] == 1.0
    assert overall["mean_iou"] == pytest.approx(1.0)
    assert result["text"]["count"] == 3
    assert result["text"]["matched"] == 2
    assert result["text"]["mismatches"][0]["class_name"] == "unit_label"
    assert result["invalid_predictions"] == []


def test_score_wrong_class_duplicate_hallucination_and_missing():
    preds = _preds([
        {"crop": "a", "class_name": "product_name", "box": [10, 10, 50, 20], "text": "TRESEMME Shampoo"},
        {"crop": "a", "class_name": "promo_badge", "box": [10, 30, 80, 60], "text": "Rp 31.900"},
        {"crop": "b", "class_name": "product_image", "box": [30, 30, 80, 90], "text": ""},
        {"crop": "b", "class_name": "product_image", "box": [31, 31, 80, 90], "text": ""},
        {"crop": "b", "class_name": "promo_badge", "box": [90, 0, 100, 10], "text": "X"},
    ])
    result = annotation_bench.score_predictions(_gt(), preds)
    overall = result["overall"]
    assert overall["gt_count"] == 4
    assert overall["pred_count"] == 5
    assert overall["tp"] == 2
    assert overall["fp"] == 3
    assert overall["fn"] == 2
    assert result["by_class"]["promo_price"]["fn"] == 1
    assert result["by_class"]["promo_price"]["fn"] == 1
    assert result["by_class"]["promo_badge"]["wrong_class"] == 1
    assert result["by_class"]["product_image"]["duplicates"] == 1
    assert result["by_class"]["unit_label"]["fn"] == 1
    reasons = sorted(item["reason"] for item in result["extra"])
    assert reasons == ["duplicate", "hallucinated", "wrong_class"]
    assert result["confusion"]["promo_badge"]["promo_price"] == 1
    assert result["confusion"]["product_name"]["product_name"] == 1
    assert len(result["missed"]) == 2


def test_score_normalizes_fractional_boxes_and_skips_invalid_predictions():
    preds = _preds([
        {"crop": "a", "class_name": "product_name", "box": [0.1, 0.1, 0.5, 0.2], "text": "x"},
        {"crop": "a", "class_name": "logo", "box": [1, 1, 10, 10], "text": "bad class"},
        {"crop": "a", "class_name": "promo_price", "box": [5, 5, 5, 10], "text": "degenerate"},
        {"crop": "missing", "class_name": "promo_price", "box": [0, 0, 10, 10], "text": "unknown crop"},
    ])
    result = annotation_bench.score_predictions(_gt(), preds)
    assert result["overall"]["pred_count"] == 1
    assert result["overall"]["tp"] == 1
    assert len(result["invalid_predictions"]) == 3
    assert {item["reason"] for item in result["invalid_predictions"]} == {
        "invalid_class", "degenerate_box", "unknown_crop",
    }


def test_score_clamps_out_of_bounds_boxes():
    preds = _preds([
        {"crop": "a", "class_name": "product_name", "box": [-5, 10, 60, 20], "text": "TRESEMME Shampoo"},
    ])
    result = annotation_bench.score_predictions(_gt(), preds)
    assert result["overall"]["tp"] == 1
    assert result["matched"][0]["box"] == [0, 10, 60, 20]


def test_annotation_bench_cli_scores_named_predictions(tmp_path):
    gt_path = tmp_path / "gt.json"
    pred_a = tmp_path / "muse.json"
    pred_b = tmp_path / "deepseek.json"
    out = tmp_path / "score.json"
    gt_path.write_text(json.dumps(_gt()), encoding="utf-8")
    perfect = _preds([
        {"crop": "a", "class_name": "product_name", "box": [10, 10, 50, 20], "text": "TRESEMME Shampoo"},
        {"crop": "a", "class_name": "promo_price", "box": [10, 30, 80, 60], "text": "Rp 31.900"},
        {"crop": "b", "class_name": "unit_label", "box": [0, 0, 20, 10], "text": "170ml"},
        {"crop": "b", "class_name": "product_image", "box": [30, 30, 80, 90], "text": ""},
    ])
    pred_a.write_text(json.dumps(perfect), encoding="utf-8")
    pred_b.write_text(json.dumps(_preds([])), encoding="utf-8")
    code = annotation_bench.main([
        "score", "--gt", str(gt_path),
        "--pred", f"muse={pred_a}",
        "--pred", f"deepseek={pred_b}",
        "--out", str(out),
    ])
    assert code == 0
    scored = json.loads(out.read_text(encoding="utf-8"))
    assert scored["models"]["muse"]["overall"]["f1"] == 1.0
    assert scored["models"]["deepseek"]["overall"]["tp"] == 0
    assert scored["iou_threshold"] == 0.5
