from __future__ import annotations

import json

import numpy as np

from research.layout_ocr import predict_annotations
from research.layout_ocr.pipeline import Detection


def test_annotate_crop_filters_clamps_ocr_and_orders_boxes():
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    calls = []

    class FakeOCR:
        def text_for(self, crop, class_name):
            calls.append((crop.shape[:2], class_name))
            return f" {class_name}-text "

    def fake_detect(_image):
        return [
            Detection("promo_price", (10, 60, 70, 90), 0.9),
            Detection("product_name", (-5, -5, 50, 20), 0.8),
            Detection("product_image", (60, 20, 100, 80), 0.7),
            Detection("promo_badge", (1, 2, 3, 4), 0.9),
            Detection("product_name", (5, 5, 30, 15), 0.1),
            Detection("header_banner", (0, 0, 20, 20), 0.9),
        ]

    predictions = predict_annotations.annotate_crop(
        image,
        fake_detect,
        FakeOCR(),
        crop_name="crop_a",
        min_element_confidence=0.25,
        min_box_size=6,
    )
    assert [p["class_name"] for p in predictions] == [
        "product_name", "product_image", "promo_price"
    ]
    assert predictions[0]["box"] == [0, 0, 50, 20]
    assert predictions[0]["text"] == "product_name-text"
    assert predictions[1]["text"] == ""
    assert predictions[2]["box"] == [10, 60, 70, 90]
    assert predictions[2]["text"] == "promo_price-text"
    assert all(p["crop"] == "crop_a" for p in predictions)
    assert calls == [((20, 50), "product_name"), ((30, 60), "promo_price")]


def test_annotate_crop_accepts_plain_ocr_callable():
    image = np.zeros((20, 20, 3), dtype=np.uint8)

    def fake_detect(_image):
        return [Detection("discount_badge", (0, 0, 10, 10), 0.9)]

    predictions = predict_annotations.annotate_crop(
        image, fake_detect, lambda _crop: "HEMAT 50%", crop_name="c"
    )
    assert predictions == [{
        "crop": "c",
        "class_name": "discount_badge",
        "box": [0, 0, 10, 10],
        "text": "HEMAT 50%",
        "confidence": 0.9,
    }]


def test_predict_folder_writes_annotation_bench_compatible_json(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    from PIL import Image
    Image.new("RGB", (40, 30)).save(images / "b.png")
    Image.new("RGB", (20, 20)).save(images / "a.png")
    out = tmp_path / "pred.json"

    def fake_detect(image):
        h, w = image.shape[:2]
        return [Detection("product_name", (1, 1, w - 1, h - 1), 0.75)]

    payload = predict_annotations.predict_folder(
        images, out, fake_detect, lambda _crop: "NAMA",
        min_element_confidence=0.25,
    )
    assert payload["annotator"] == "ocr-pipeline-stage2"
    assert payload["crop_count"] == 2
    assert [p["crop"] for p in payload["predictions"]] == ["a", "b"]
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["predictions"][0]["text"] == "NAMA"
    assert saved["predictions"][1]["box"] == [1, 1, 39, 29]
