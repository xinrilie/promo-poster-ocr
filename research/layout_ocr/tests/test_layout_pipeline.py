from __future__ import annotations

import numpy as np
import pytest

from research.layout_ocr.pipeline import Detection, RapidOCRText, UltralyticsDetector, analyze_poster, parse_rupiah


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
        ("Rp 26 .500", 26500),
        ("RP21.9 006", 21900),
        ("Rp15.0002", 15000),
        ("Rp 1O.000", 10000),
        ("Rp l5.000", 15000),
        ("Rp S.000", 5000),
    ],
)
def test_parse_rupiah(text, expected):
    assert parse_rupiah(text) == expected


class _FakeOcrOutput:
    def __init__(self, txts):
        self.txts = txts


class _FakeOcrEngine:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append(dict(kwargs))
        return _FakeOcrOutput(self.responses.pop(0))


def test_rapidocr_text_uses_rec_only_for_price_classes():
    crop = np.zeros((20, 60, 3), dtype=np.uint8)
    for class_name, text in (
        ("promo_price", "26.500"),
        ("normal_price", "45.000"),
    ):
        ocr = RapidOCRText()
        engine = _FakeOcrEngine([[text]])
        ocr._engine = engine
        assert ocr.text_for(crop, class_name) == text
        assert engine.calls == [{"use_det": False, "use_cls": False, "use_rec": True}]


def test_rapidocr_text_badges_expand_single_token_rec_to_multiline_full_layout():
    crop = np.zeros((20, 60, 3), dtype=np.uint8)
    ocr = RapidOCRText()
    engine = _FakeOcrEngine([["GRATI"], ["BELI 2", "GRATIS 1", "SIDOMUNCUL"]])
    ocr._engine = engine
    assert ocr.text_for(crop, "bundle_badge") == "BELI 2 GRATIS 1 SIDOMUNCUL"
    assert [call["use_det"] for call in engine.calls] == [False, True]

    ocr2 = RapidOCRText()
    engine2 = _FakeOcrEngine([["2 Pcs"]])
    ocr2._engine = engine2
    assert ocr2.text_for(crop, "bundle_badge") == "2 Pcs"
    assert engine2.calls == [{"use_det": False, "use_cls": False, "use_rec": True}]

    ocr3 = RapidOCRText()
    engine3 = _FakeOcrEngine([["TEBUS"], ["TEBUS"]])
    ocr3._engine = engine3
    assert ocr3.text_for(crop, "promo_badge") == "TEBUS"
    assert [call["use_det"] for call in engine3.calls] == [False, True]


def test_rapidocr_text_uses_full_pipeline_for_multiline_and_badges():
    crop = np.zeros((20, 60, 3), dtype=np.uint8)
    for class_name in ("product_name", "unit_label", "discount_badge"):
        ocr = RapidOCRText()
        engine = _FakeOcrEngine([["TRESEMME", "Shampoo"]])
        ocr._engine = engine
        assert ocr.text_for(crop, class_name) == "TRESEMME Shampoo"
        assert engine.calls == [{"use_det": True, "use_cls": True, "use_rec": True}]


def test_rapidocr_text_falls_back_between_rec_only_and_full():
    crop = np.zeros((20, 60, 3), dtype=np.uint8)
    ocr = RapidOCRText()
    engine = _FakeOcrEngine([[], ["Rp 10.000"]])
    ocr._engine = engine
    assert ocr.text_for(crop, "promo_price") == "Rp 10.000"
    assert [call["use_det"] for call in engine.calls] == [False, True]

    ocr2 = RapidOCRText()
    engine2 = _FakeOcrEngine([[], ["AQUA"]])
    ocr2._engine = engine2
    assert ocr2.text_for(crop, "product_name") == "AQUA"
    assert [call["use_det"] for call in engine2.calls] == [True, False]


def test_rapidocr_text_default_call_uses_full_pipeline():
    crop = np.zeros((20, 60, 3), dtype=np.uint8)
    ocr = RapidOCRText()
    engine = _FakeOcrEngine([["TEBUS"]])
    ocr._engine = engine
    assert ocr(crop) == "TEBUS"
    assert engine.calls == [{"use_det": True, "use_cls": True, "use_rec": True}]


def test_rapidocr_text_orders_fragments_top_to_bottom_then_left_to_right():
    crop = np.zeros((20, 60, 3), dtype=np.uint8)

    class _BoxedOutput:
        txts = ["20%", "MEMBER", "HEMAT", "RIGHT", "LEFT"]
        boxes = [
            [[10, 10], [40, 10], [40, 18], [10, 18]],
            [[5, 0], [30, 0], [30, 8], [5, 8]],
            [[8, 5], [35, 5], [35, 13], [8, 13]],
            [[30, 20], [55, 20], [55, 28], [30, 28]],
            [[0, 20], [25, 20], [25, 28], [0, 28]],
        ]

    class _BoxedEngine:
        def __call__(self, image, **kwargs):
            return _BoxedOutput()

    ocr = RapidOCRText()
    ocr._engine = _BoxedEngine()
    assert ocr.text_for(crop, "discount_badge") == "MEMBER HEMAT 20% LEFT RIGHT"


def test_analyze_poster_passes_element_class_to_class_aware_ocr():
    image = np.zeros((60, 100, 3), dtype=np.uint8)

    class _ClassAwareOcr:
        def __init__(self):
            self.calls = []

        def text_for(self, crop, class_name=None):
            self.calls.append(class_name)
            return {"product_name": "AQUA", "promo_price": "Rp 5.000"}.get(class_name, "")

        def __call__(self, crop):
            raise AssertionError("__call__ seharusnya tidak dipakai kalau text_for ada")

    ocr = _ClassAwareOcr()

    def stage1_detect(_img):
        return [Detection("product_card", (0, 0, 100, 60), 0.9)]

    def stage2_detect(_crop):
        return [
            Detection("product_name", (0, 0, 50, 20), 0.9),
            Detection("promo_price", (0, 30, 50, 50), 0.9),
        ]

    result = analyze_poster(image, stage1_detect, stage2_detect, ocr)
    assert ocr.calls == ["product_name", "promo_price"]
    assert result["cards"][0]["fields"]["product_name"] == ["AQUA"]
    assert result["cards"][0]["fields"]["promo_price"] == ["Rp 5.000"]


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
