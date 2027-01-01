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
        "needs_review": False,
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


def test_annotate_crop_dedupes_overlapping_same_class_boxes_keep_largest_area():
    image = np.zeros((260, 300, 3), dtype=np.uint8)

    def fake_detect(_image):
        return [
            Detection("bundle_badge", (70, 206, 232, 230), 0.30),
            Detection("bundle_badge", (140, 206, 221, 230), 0.44),
            Detection("bundle_badge", (73, 207, 125, 229), 0.39),
            Detection("bundle_badge", (148, 164, 219, 198), 0.92),
        ]

    predictions = predict_annotations.annotate_crop(
        image, fake_detect, lambda _crop: "Beli 2 Harga/pck", crop_name="c"
    )
    assert [p["box"] for p in predictions] == [
        [148, 164, 219, 198],
        [70, 206, 232, 230],
    ]
    assert all(p["class_name"] == "bundle_badge" for p in predictions)


def test_annotate_crop_keeps_same_box_for_different_classes():
    image = np.zeros((80, 120, 3), dtype=np.uint8)

    def fake_detect(_image):
        return [
            Detection("discount_badge", (10, 10, 60, 40), 0.8),
            Detection("normal_price", (10, 10, 60, 40), 0.6),
        ]

    predictions = predict_annotations.annotate_crop(
        image, fake_detect, lambda _crop: "HEMAT 50%", crop_name="c"
    )
    assert [p["class_name"] for p in predictions] == ["discount_badge", "normal_price"]


def test_annotate_crop_drops_badges_inside_product_image_even_with_promo_text():
    image = np.zeros((100, 140, 3), dtype=np.uint8)
    image[20:50, 20:60] = 1
    image[55:80, 20:60] = 2
    image[10:30, 100:130] = 3

    def fake_detect(_image):
        return [
            Detection("product_image", (10, 10, 90, 90), 0.8),
            Detection("bundle_badge", (20, 20, 60, 50), 0.5),
            Detection("discount_badge", (20, 55, 60, 80), 0.9),
            Detection("promo_badge", (100, 10, 130, 30), 0.3),
        ]

    def fake_ocr(crop):
        value = int(crop.mean())
        return {1: "ANTI NODA SIGNATURE PERFUME", 2: "HEMAT 20%", 3: "MANIS&"}[value]

    predictions = predict_annotations.annotate_crop(
        image, fake_detect, fake_ocr, crop_name="c"
    )
    assert [p["class_name"] for p in predictions] == [
        "product_image", "promo_badge"
    ]
    assert [p["box"] for p in predictions] == [
        [10, 10, 90, 90], [100, 10, 130, 30]
    ]
    assert all(p["text"] != "ANTI NODA SIGNATURE PERFUME" for p in predictions)
    assert all("HEMAT 20%" != p["text"] for p in predictions)


def test_annotate_crop_drops_non_badge_labels_inside_product_image():
    image = np.zeros((100, 150, 3), dtype=np.uint8)
    image[20:40, 20:60] = 1
    image[60:80, 100:140] = 2

    def fake_detect(_image):
        return [
            Detection("product_image", (10, 10, 90, 90), 0.8),
            Detection("normal_price", (20, 20, 60, 40), 0.9),
            Detection("promo_price", (100, 60, 140, 80), 0.9),
        ]

    def fake_ocr(crop):
        value = int(crop.mean())
        return {1: "Rp 15.000", 2: "Rp 9.900"}[value]

    predictions = predict_annotations.annotate_crop(
        image, fake_detect, fake_ocr, crop_name="c"
    )
    assert [p["class_name"] for p in predictions] == [
        "product_image", "promo_price"
    ]
    assert [p["box"] for p in predictions] == [
        [10, 10, 90, 90], [100, 60, 140, 80]
    ]


def test_annotate_crop_flags_needs_review_for_low_conf_or_bad_text():
    image = np.zeros((100, 120, 3), dtype=np.uint8)

    def fake_detect(_image):
        return [
            Detection("normal_price", (0, 0, 30, 20), 0.35),
            Detection("normal_price", (0, 20, 30, 40), 0.9),
            Detection("promo_price", (0, 40, 30, 60), 0.9),
            Detection("product_name", (0, 60, 30, 80), 0.9),
            Detection("discount_badge", (0, 80, 30, 100), 0.9),
        ]

    texts = {0: "Rp 15.000", 20: "abc", 40: "Rp 14.400", 60: "", 80: "HEMAT 50%"}
    calls = {"i": 0}
    y_values = [0, 20, 40, 60, 80]

    def fake_ocr(_crop):
        value = texts[y_values[calls["i"]]]
        calls["i"] += 1
        return value

    predictions = predict_annotations.annotate_crop(
        image, fake_detect, fake_ocr, crop_name="c"
    )
    assert [p["needs_review"] for p in predictions] == [True, True, False, True, False]


def test_needs_review_flags_price_without_plausible_amount():
    assert predict_annotations.needs_review({
        "class_name": "promo_price", "text": "Mask 30g", "confidence": 0.9
    }) is True
    assert predict_annotations.needs_review({
        "class_name": "promo_price", "text": "Rp 14.400", "confidence": 0.9
    }) is False


def test_needs_review_flags_badge_without_promo_keyword():
    assert predict_annotations.needs_review({
        "class_name": "promo_badge", "text": "MANIS & GURIH", "confidence": 0.9
    }) is True
    assert predict_annotations.needs_review({
        "class_name": "promo_badge", "text": "PROMO", "confidence": 0.9
    }) is False
    assert predict_annotations.needs_review({
        "class_name": "discount_badge", "text": "HEMAT 25%", "confidence": 0.9
    }) is False
