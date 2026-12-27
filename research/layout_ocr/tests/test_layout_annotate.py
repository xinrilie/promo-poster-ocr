from __future__ import annotations

from research.layout_ocr import annotate


def test_write_boxes_roundtrips_class_ids_and_coordinates(tmp_path):
    classes = ("product_card", "header_banner", "footer_info")
    label_path = tmp_path / "poster.txt"
    boxes = [(0, 10, 20, 110, 120), (2, 0, 180, 120, 200)]
    written = annotate.write_boxes(label_path, boxes, 120, 200, classes)
    assert written == label_path
    loaded = annotate.read_boxes(label_path, classes, 120, 200)
    assert loaded == [(0, 10, 20, 110, 120), (2, 0, 180, 120, 200)]

def test_resolve_boxes_prefers_saved_label_over_prelabel(tmp_path):
    classes = ("product_name", "product_image", "normal_price", "promo_price")
    from research.layout_ocr import schema

    label_path = tmp_path / "img.txt"
    prelabel_path = tmp_path / "pre" / "img.txt"
    schema.save_yolo_labels(label_path, [schema.box_to_yolo((10, 10, 50, 50), 100, 100, 0)])
    schema.save_yolo_labels(
        prelabel_path,
        [
            schema.box_to_yolo((10, 10, 50, 50), 100, 100, 0),
            schema.box_to_yolo((60, 60, 90, 90), 100, 100, 3),
        ],
    )

    assert annotate.resolve_boxes(label_path, prelabel_path, classes, 100, 100) == [
        (0, 10, 10, 50, 50)
    ]


def test_resolve_boxes_falls_back_to_prelabel_then_empty(tmp_path):
    classes = ("product_name", "product_image", "normal_price", "promo_price")
    from research.layout_ocr import schema

    label_path = tmp_path / "img.txt"
    prelabel_path = tmp_path / "pre" / "img.txt"
    schema.save_yolo_labels(prelabel_path, [schema.box_to_yolo((60, 60, 90, 90), 100, 100, 3)])
    assert annotate.resolve_boxes(label_path, prelabel_path, classes, 100, 100) == [
        (3, 60, 60, 90, 90)
    ]

    empty_label = tmp_path / "empty.txt"
    empty_label.write_text("", encoding="utf-8")
    assert annotate.resolve_boxes(empty_label, tmp_path / "missing_pre.txt", classes, 100, 100) == []
