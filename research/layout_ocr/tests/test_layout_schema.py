from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from research.layout_ocr import schema


def test_stage_classes_exposes_fixed_taxonomy():
    assert schema.STAGE1_CLASSES == ("product_card", "header_banner", "footer_info")
    assert schema.STAGE2_CLASSES == (
        "product_name",
        "product_image",
        "normal_price",
        "promo_price",
        "unit_label",
        "discount_badge",
        "promo_badge",
        "bundle_badge",
    )
    assert schema.stage_classes("stage1") == schema.STAGE1_CLASSES
    assert schema.stage_classes("stage2") == schema.STAGE2_CLASSES
    with pytest.raises(ValueError):
        schema.stage_classes("stage3")


def test_box_to_yolo_normalizes_and_roundtrips():
    row = schema.box_to_yolo((100, 50, 300, 250), 1000, 500, 2)
    assert row[0] == 2
    assert row[1] == pytest.approx(0.2)
    assert row[2] == pytest.approx(0.3)
    assert row[3] == pytest.approx(0.2)
    assert row[4] == pytest.approx(0.4)

    class_id, x1, y1, x2, y2 = schema.yolo_to_box(*row, 1000, 500)
    assert (class_id, x1, y1, x2, y2) == (2, 100, 50, 300, 250)


def test_box_to_yolo_rejects_degenerate_box_and_clamps_out_of_bounds():
    with pytest.raises(ValueError):
        schema.box_to_yolo((10, 10, 10, 50), 100, 100, 0)
    assert schema.clamp_box((-5, -5, 120, 50), 100, 100) == (0, 0, 100, 50)
    row = schema.box_to_yolo((-5, -5, 120, 50), 100, 100, 0)
    assert row[1] == pytest.approx(0.5)
    assert row[2] == pytest.approx(0.25)
    assert row[3] == pytest.approx(1.0)
    assert row[4] == pytest.approx(0.5)


def test_save_and_load_yolo_labels_roundtrip(tmp_path):
    path = tmp_path / "labels" / "poster.txt"
    rows = [(0, 0.2, 0.3, 0.2, 0.4), (1, 0.5, 0.5, 0.1, 0.1)]
    written = schema.save_yolo_labels(path, rows)
    assert written == path
    loaded = schema.load_yolo_labels(path, 3)
    assert len(loaded) == 2
    assert loaded[0][0] == 0
    assert loaded[1][0] == 1
    assert loaded[0][1] == pytest.approx(0.2, abs=1e-6)
    assert loaded[1][4] == pytest.approx(0.1, abs=1e-6)


def test_load_yolo_labels_skips_invalid_lines(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "9 0.1 0.1 0.1 0.1\n"
        "junk\n"
        "0.5 0.5 0.2 0.2\n"
        "1 0.5 0.5 0.0 0.2\n",
        encoding="utf-8",
    )
    loaded = schema.load_yolo_labels(path, 3)
    assert len(loaded) == 1
    assert schema.load_yolo_labels(tmp_path / "missing.txt", 3) == []


def test_write_data_yaml_contains_split_paths_and_names(tmp_path):
    dataset_dir = tmp_path / "stage1"
    dataset_dir.mkdir()
    path = schema.write_data_yaml(dataset_dir / "data.yaml", dataset_dir, ("product_card", "header_banner"))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert Path(data["path"]) == dataset_dir.resolve()
    assert data["train"] == "images/train"
    assert data["val"] == "images/val"
    assert data["names"] == {0: "product_card", 1: "header_banner"}
