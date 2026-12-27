from __future__ import annotations

import numpy as np
import pytest

from research.layout_ocr.pipeline import Detection, UltralyticsDetector, analyze_poster, parse_rupiah


def test_analyze_poster_crops_cards_and_ocr_text_elements():
    image = np.zeros((200, 120, 3), dtype=np.uint8)
    card = image[20:180, 10:110]
    card[0:20, :] = 10
    card[20:110, :] = 50
    card[110:150, :] = 200
    card[150:160, :] = 100

    def stage1_detect(img):
        assert img.shape == (200, 120, 3)
        return [
            Detection("header_banner", (0, 0, 120, 18), 0.99),
            Detection("product_card", (10, 20, 110, 180), 0.95),
        ]

    ocr_calls: list[int] = []

    def ocr_text(crop):
        value = int(crop.mean())
        ocr_calls.append(value)
        return {10: "FILMA Minyak Goreng 2000ml", 200: "Rp 41.500", 100: "Rp/pck"}.get(value, "")

    def stage2_detect(crop):
        assert crop.shape == (160, 100, 3)
        return [
            Detection("promo_price", (5, 110, 95, 150), 0.9),
            Detection("product_name", (0, 0, 100, 20), 0.92),
            Detection("product_image", (0, 20, 100, 110), 0.99),
            Detection("unit_label", (0, 150, 100, 160), 0.8),
        ]

    result = analyze_poster(image, stage1_detect, stage2_detect, ocr_text)

    assert len(result["cards"]) == 1
    card_result = result["cards"][0]
    assert card_result["card_box"] == [10, 20, 110, 180]
    assert card_result["fields"]["product_name"] == ["FILMA Minyak Goreng 2000ml"]
    assert card_result["fields"]["promo_price"] == ["Rp 41.500"]
    assert card_result["fields"]["normal_price"] == []
    assert card_result["fields"]["unit_label"] == ["Rp/pck"]
    assert ocr_calls == [10, 200, 100]
    elements = {e["class_name"]: e for e in card_result["elements"]}
    assert elements["product_image"]["text"] is None
    assert elements["product_name"]["box"] == [0, 0, 100, 20]
    assert result["headers"][0]["box"] == [0, 0, 120, 18]
    assert result["footers"] == []


def test_analyze_poster_respects_confidence_thresholds_and_skips_unknown_classes():
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    stage2_sizes: list[tuple[int, ...]] = []

    def stage1_detect(_img):
        return [
            Detection("product_card", (0, 0, 40, 60), 0.4),
            Detection("product_card", (50, 0, 100, 60), 0.9),
        ]

    def stage2_detect(crop):
        stage2_sizes.append(crop.shape)
        return [
            Detection("product_name", (0, 0, 50, 20), 0.9),
            Detection("promo_price", (0, 30, 50, 20), 0.2),
            Detection("logo", (0, 40, 50, 10), 0.99),
        ]

    result = analyze_poster(
        image,
        stage1_detect,
        stage2_detect,
        lambda crop: "X",
        min_card_confidence=0.5,
        min_element_confidence=0.5,
    )

    assert len(stage2_sizes) == 1
    assert stage2_sizes[0] == (60, 50, 3)
    assert len(result["cards"]) == 1
    card_result = result["cards"][0]
    assert card_result["card_box"] == [50, 0, 100, 60]
    assert [e["class_name"] for e in card_result["elements"]] == ["product_name"]
    assert card_result["fields"]["product_name"] == ["X"]
    assert card_result["fields"]["promo_price"] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rp 41.500", 41500),
        ("41.500", 41500),
        ("Rp12.900,-", 12900),
        ("Rp. 8.000", 8000),
        ("2.500 /pcs", 2500),
        ("Diskon 20% Rp 9.900", 9900),
        ("HEMAT 30%", None),
        ("Rp/pck", None),
        ("", None),
    ],
)
def test_parse_rupiah(text, expected):
    assert parse_rupiah(text) == expected


def test_ultralytics_detector_validates_stage_before_loading_weights():
    with pytest.raises(ValueError):
        UltralyticsDetector("missing.pt", stage="stage9")

class _Scalar:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value

    def tolist(self):
        return self._value


class _FakeBox:
    def __init__(self, cls, xyxy, conf):
        self.cls = _Scalar(cls)
        self.xyxy = [_Scalar(xyxy)]
        self.conf = _Scalar(conf)


class _FakeResult:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class _FakeModel:
    def predict(self, **kwargs):
        assert kwargs["imgsz"] == 640
        return [_FakeResult(
            [
                _FakeBox(0, [10, 20, 50, 60], 0.88),
                _FakeBox(1, [0, 0, 5, 5], 0.5),
                _FakeBox(2, [1, 1, 9, 9], 0.9),
            ],
            {0: "promo_card", 1: "header_banner", 2: "logo"},
        )]


def test_ultralytics_detector_maps_legacy_promo_card_and_skips_unknown_classes():
    detector = UltralyticsDetector("dummy.pt", "stage1", imgsz=640, conf=0.25)
    detector._model = _FakeModel()
    detections = detector(np.zeros((100, 100, 3), dtype=np.uint8))
    assert detections == [
        Detection("product_card", (10, 20, 50, 60), 0.88),
        Detection("header_banner", (0, 0, 5, 5), 0.5),
    ]
