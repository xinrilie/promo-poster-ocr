from __future__ import annotations

import json

import numpy as np

from research.layout_ocr import ocr_bench


def test_normalize_ocr_text_strips_punctuation_and_case():
    assert ocr_bench.normalize_ocr_text("  HEMAT 20%!! ") == "hemat 20"
    assert ocr_bench.normalize_ocr_text("Rp 31.900") == "rp 31 900"
    assert ocr_bench.normalize_ocr_text(None) == ""


def test_score_predictions_matches_prices_numerically_and_names_fuzzily():
    gt = [
        {"id": "c:0", "crop": "c", "class_name": "product_name", "box": [0, 0, 5, 5], "text": "TRESEMME Shampoo"},
        {"id": "c:1", "crop": "c", "class_name": "promo_price", "box": [0, 0, 5, 5], "text": "Rp 31.900"},
        {"id": "c:2", "crop": "c", "class_name": "normal_price", "box": [0, 0, 5, 5], "text": "45.000"},
        {"id": "c:3", "crop": "c", "class_name": "discount_badge", "box": [0, 0, 5, 5], "text": "HEMAT 20%"},
        {"id": "c:4", "crop": "c", "class_name": "bundle_badge", "box": [0, 0, 5, 5], "text": "2 Lebih Hemat"},
    ]
    pred = [
        {"id": "c:0", "text": "Tresemme Shampoo"},
        {"id": "c:1", "text": "31.900"},
        {"id": "c:2", "text": "45.000"},
        {"id": "c:3", "text": "Hemat 20%"},
        {"id": "c:4", "text": "2 Lebih"},
    ]
    result = ocr_bench.score_predictions(gt, pred)
    assert result["overall"]["count"] == 5
    assert result["overall"]["matched"] == 4
    assert result["overall"]["accuracy"] == 4 / 5
    by_class = result["by_class"]
    assert by_class["product_name"]["matched"] == 1
    assert by_class["promo_price"]["matched"] == 1
    assert by_class["promo_price"]["parse_rate"] == 1.0
    assert by_class["normal_price"]["matched"] == 1
    assert by_class["discount_badge"]["matched"] == 1
    assert by_class["bundle_badge"]["matched"] == 0
    assert len(result["mismatches"]) == 1
    assert result["mismatches"][0]["id"] == "c:4"


def test_score_predictions_handles_missing_and_extra_predictions():
    gt = [
        {"id": "c:0", "crop": "c", "class_name": "normal_price", "box": [0, 0, 5, 5], "text": "10.000"},
        {"id": "c:1", "crop": "c", "class_name": "unit_label", "box": [0, 0, 5, 5], "text": "170ml"},
    ]
    pred = [{"id": "c:0", "text": "10.000"}, {"id": "c:9", "text": "extra"}]
    result = ocr_bench.score_predictions(gt, pred)
    assert result["overall"]["count"] == 2
    assert result["overall"]["matched"] == 1
    assert result["overall"]["missing_predictions"] == 1
    assert result["overall"]["extra_predictions"] == 1


def test_run_ocr_on_elements_crops_boxes_and_records_text():
    elements = [
        {"id": "c:0", "crop": "c", "class_name": "product_name", "box": [2, 3, 7, 9], "text": "GT"},
        {"id": "c:1", "crop": "c", "class_name": "promo_price", "box": [0, 0, 4, 4], "text": "Rp 1.000"},
    ]
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    calls = []

    def fake_ocr(crop):
        calls.append(crop.shape[:2])
        return " OCR text "

    pred = ocr_bench.run_ocr_on_elements(elements, load_image=lambda crop: image, ocr_text=fake_ocr)
    assert [p["id"] for p in pred] == ["c:0", "c:1"]
    assert [p["text"] for p in pred] == ["OCR text", "OCR text"]
    assert calls == [(6, 5), (4, 4)]


def test_run_ocr_on_elements_uses_class_aware_adapter_text_for():
    elements = [
        {"id": "c:0", "crop": "c", "class_name": "product_name", "box": [0, 0, 4, 4], "text": "GT"},
        {"id": "c:1", "crop": "c", "class_name": "promo_price", "box": [0, 0, 4, 4], "text": "Rp 1.000"},
    ]
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    class _Adapter:
        def __init__(self):
            self.calls = []

        def text_for(self, crop, class_name=None):
            self.calls.append(class_name)
            return f"text-{class_name}"

        def __call__(self, crop):
            raise AssertionError("__call__ seharusnya tidak dipakai kalau text_for ada")

    adapter = _Adapter()
    pred = ocr_bench.run_ocr_on_elements(elements, load_image=lambda crop: image, ocr_text=adapter)
    assert adapter.calls == ["product_name", "promo_price"]
    assert [p["text"] for p in pred] == ["text-product_name", "text-promo_price"]


def test_ocr_bench_cli_score_writes_result(tmp_path, capsys):
    gt_path = tmp_path / "gt.json"
    pred_path = tmp_path / "pred.json"
    out_path = tmp_path / "out.json"
    gt = {"version": 1, "elements": [
        {"id": "c:0", "crop": "c", "class_name": "normal_price", "box": [0, 0, 5, 5], "text": "10.000"},
    ]}
    gt_path.write_text(json.dumps(gt), encoding="utf-8")
    pred_path.write_text(json.dumps([{"id": "c:0", "text": "Rp 10.000"}]), encoding="utf-8")
    code = ocr_bench.main(["score", "--gt", str(gt_path), "--pred", str(pred_path), "--out", str(out_path)])
    assert code == 0
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result["overall"]["matched"] == 1
