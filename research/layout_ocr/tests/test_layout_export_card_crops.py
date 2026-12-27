from __future__ import annotations

import csv

import numpy as np
import pytest
from PIL import Image

from research.layout_ocr import export_card_crops
from research.layout_ocr.pipeline import Detection


def test_crop_card_applies_padding_and_clamps_to_bounds():
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    crop, box = export_card_crops.crop_card(image, (10, 20, 50, 60), padding=0.1)
    assert box == (6, 16, 54, 64)
    assert crop.shape == (48, 48, 3)


def test_crop_card_rejects_degenerate_box():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        export_card_crops.crop_card(image, (10, 10, 10, 30))


def test_export_card_crops_saves_product_cards_and_manifest(tmp_path):
    images_dir = tmp_path / "posters"
    images_dir.mkdir()
    Image.fromarray(np.full((100, 120, 3), 200, dtype=np.uint8)).save(images_dir / "poster_a.png")
    out_dir = tmp_path / "crops"

    def fake_detector(image):
        assert image.shape == (100, 120, 3)
        return [
            Detection("header_banner", (0, 0, 120, 10), 0.99),
            Detection("product_card", (10, 20, 50, 60), 0.8),
            Detection("product_card", (60, 30, 110, 90), 0.9),
            Detection("product_card", (0, 0, 5, 5), 0.1),
        ]

    rows = export_card_crops.export_cards(
        images_dir, out_dir, fake_detector, min_confidence=0.25, padding=0.0
    )

    assert [row["crop_image"] for row in rows] == [
        "poster_a__card_01.png",
        "poster_a__card_02.png",
    ]
    assert [row["confidence"] for row in rows] == [0.8, 0.9]
    crop_one = Image.open(out_dir / "images" / "poster_a__card_01.png")
    assert crop_one.size == (40, 40)
    manifest = list(csv.DictReader((out_dir / "crops.csv").open(encoding="utf-8")))
    assert len(manifest) == 2
    assert manifest[0]["source_image"] == "poster_a.png"
    assert manifest[1]["crop_image"] == "poster_a__card_02.png"

def test_export_cards_from_labels_uses_ground_truth_boxes_sorted_and_ignores_other_classes(tmp_path):
    from research.layout_ocr import schema

    images_dir = tmp_path / "posters"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    array = np.zeros((100, 120, 3), dtype=np.uint8)
    array[10:50, 10:50] = 200  # card A
    array[40:90, 60:110] = 120  # card B
    Image.fromarray(array).save(images_dir / "poster_a.png")
    rows = [
        schema.box_to_yolo((60, 40, 110, 90), 120, 100, 0),  # B, listed first in file
        schema.box_to_yolo((10, 10, 50, 50), 120, 100, 0),  # A
        schema.box_to_yolo((0, 0, 120, 8), 120, 100, 1),  # header_banner: ignore
    ]
    schema.save_yolo_labels(labels_dir / "poster_a.txt", rows)

    out_dir = tmp_path / "crops"
    exported = export_card_crops.export_cards_from_labels(
        images_dir, labels_dir, out_dir, padding=0.0
    )

    assert [row["crop_image"] for row in exported] == [
        "poster_a__card_01.png",
        "poster_a__card_02.png",
    ]
    assert [row["confidence"] for row in exported] == [1.0, 1.0]
    first = np.asarray(Image.open(out_dir / "images" / "poster_a__card_01.png"))
    assert first.shape == (40, 40, 3)
    assert int(first[5, 5, 0]) == 200  # card A content, not B
    second = np.asarray(Image.open(out_dir / "images" / "poster_a__card_02.png"))
    assert second.shape == (50, 50, 3)
    assert int(second[5, 5, 0]) == 120
    manifest = list(csv.DictReader((out_dir / "crops.csv").open(encoding="utf-8")))
    assert len(manifest) == 2
    assert manifest[0]["x1"] == "10" and manifest[0]["y1"] == "10"
    assert manifest[1]["x2"] == "110" and manifest[1]["y2"] == "90"


def test_export_cards_from_labels_skips_images_without_labels(tmp_path):
    images_dir = tmp_path / "posters"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.fromarray(np.zeros((60, 60, 3), dtype=np.uint8)).save(images_dir / "unlabelled.png")

    exported = export_card_crops.export_cards_from_labels(images_dir, labels_dir, tmp_path / "crops")

    assert exported == []
    assert (tmp_path / "crops" / "crops.csv").exists()
