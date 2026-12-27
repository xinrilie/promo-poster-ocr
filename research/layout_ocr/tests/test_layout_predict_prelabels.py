from pathlib import Path

from PIL import Image

from research.layout_ocr import pipeline, predict_prelabels, schema


def test_detection_rows_filters_classes_and_tiny_boxes():
    classes = schema.STAGE2_CLASSES
    detections = [
        pipeline.Detection("product_name", (10, 10, 110, 50), 0.9),
        pipeline.Detection("promo_price", (100, 100, 102, 140), 0.8),
        pipeline.Detection("unknown_class", (0, 0, 50, 50), 0.9),
    ]
    rows = predict_prelabels.detection_rows(detections, classes, 200, 100)
    assert len(rows) == 1
    class_id, cx, cy, bw, bh = rows[0]
    assert class_id == classes.index("product_name")
    assert cx == 0.3 and cy == 0.3
    assert bw == 0.5 and bh == 0.4


def test_predict_prelabels_writes_txt_per_image(tmp_path: Path):
    images = tmp_path / "images"
    out = tmp_path / "out"
    images.mkdir()
    Image.new("RGB", (100, 80), "white").save(images / "a.jpg")
    Image.new("RGB", (100, 80), "white").save(images / "b.png")

    def detect(_image):
        return [pipeline.Detection("promo_price", (10, 10, 90, 40), 0.8)]

    counts = predict_prelabels.predict_prelabels(images, out, detect)
    assert counts == {"a": 1, "b": 1}
    rows = schema.load_yolo_labels(out / "a.txt", len(schema.STAGE2_CLASSES))
    assert len(rows) == 1
    assert rows[0][0] == schema.STAGE2_CLASSES.index("promo_price")
    assert (out / "b.txt").exists()


def test_predict_prelabels_only_missing_keeps_existing(tmp_path: Path):
    images = tmp_path / "images"
    out = tmp_path / "out"
    images.mkdir()
    out.mkdir()
    Image.new("RGB", (100, 80), "white").save(images / "a.jpg")
    Image.new("RGB", (100, 80), "white").save(images / "b.jpg")
    existing = "2 0.5 0.5 0.5 0.5\n"
    (out / "a.txt").write_text(existing, encoding="utf-8")

    def detect(_image):
        return [pipeline.Detection("promo_price", (10, 10, 90, 40), 0.8)]

    counts = predict_prelabels.predict_prelabels(
        images, out, detect, only_missing=True
    )
    assert counts == {"b": 1}
    assert (out / "a.txt").read_text(encoding="utf-8") == existing
