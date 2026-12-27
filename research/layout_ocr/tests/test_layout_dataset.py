from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

from PIL import Image

from research.layout_ocr import dataset, schema


def make_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def test_collect_pool_dedupes_identical_content_across_sources(tmp_path):
    src_a = tmp_path / "a"
    src_b = tmp_path / "b"
    first = make_image(src_a / "poster1.png", (200, 10, 10))
    duplicate = src_b / "copy_of_poster1.png"
    duplicate.parent.mkdir(parents=True)
    shutil.copy2(first, duplicate)
    make_image(src_b / "poster2.jpg", (10, 200, 10), size=(80, 60))

    pool = tmp_path / "pool"
    entries = dataset.collect_pool([src_a, src_b], pool)

    assert len(entries) == 2
    assert len(list((pool / "images").glob("*"))) == 2
    manifest = list(csv.DictReader((pool / "manifest.csv").open(encoding="utf-8")))
    assert len(manifest) == 2
    by_sha = {row["sha256"]: row for row in manifest}
    duplicate_sha = hashlib.sha256(first.read_bytes()).hexdigest()
    assert "poster1.png" in by_sha[duplicate_sha]["sources"]
    assert "copy_of_poster1.png" in by_sha[duplicate_sha]["sources"]
    assert all(int(row["width"]) > 0 for row in manifest)


def test_collect_pool_skips_unreadable_files(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "broken.png").write_bytes(b"not an image")
    make_image(src / "ok.png", (1, 2, 3))

    entries = dataset.collect_pool([src], tmp_path / "pool")

    assert len(entries) == 1
    assert int(entries[0]["width"]) == 64
    assert int(entries[0]["height"]) == 48


def test_import_labels_by_hash_matches_renamed_duplicates(tmp_path):
    source_images = tmp_path / "source_images"
    source_labels = tmp_path / "source_labels"
    pool_images = tmp_path / "pool_images"
    make_image(source_images / "original_name.png", (50, 60, 70))
    source_labels.mkdir()
    (source_labels / "original_name.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    pool_images.mkdir(parents=True)
    shutil.copy2(source_images / "original_name.png", pool_images / "renamed_hash.png")
    make_image(pool_images / "no_label.png", (99, 1, 1))

    out_labels = tmp_path / "labels"
    count = dataset.import_labels_by_hash(pool_images, out_labels, source_images, source_labels)

    assert count == 1
    written = out_labels / "renamed_hash.txt"
    assert written.exists()
    assert written.read_text(encoding="utf-8").strip() == "0 0.5 0.5 0.25 0.25"
    assert not (out_labels / "no_label.txt").exists()


def test_split_dataset_copies_labelled_images_and_writes_yaml(tmp_path):
    images = tmp_path / "pool" / "images"
    labels = tmp_path / "pool" / "labels"
    labels.mkdir(parents=True)
    for index in range(5):
        make_image(images / f"img{index}.png", (index * 10, 20, 30))
        if index < 4:
            (labels / f"img{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    out = tmp_path / "stage1"
    summary = dataset.split_dataset(images, labels, out, schema.STAGE1_CLASSES, val_ratio=0.25, seed=7)

    assert summary == {"total": 4, "train": 3, "val": 1, "skipped_unlabelled": 1}
    train_names = sorted(p.name for p in (out / "images" / "train").glob("*"))
    val_names = sorted(p.name for p in (out / "images" / "val").glob("*"))
    assert set(train_names) | set(val_names) == {"img0.png", "img1.png", "img2.png", "img3.png"}
    for name in train_names:
        assert (out / "labels" / "train" / f"{Path(name).stem}.txt").exists()
    for name in val_names:
        assert (out / "labels" / "val" / f"{Path(name).stem}.txt").exists()
    yaml_text = (out / "data.yaml").read_text(encoding="utf-8")
    assert "product_card" in yaml_text
    assert "images/train" in yaml_text
    assert "images/val" in yaml_text


def test_split_dataset_is_deterministic_for_same_seed(tmp_path):
    images = tmp_path / "pool" / "images"
    labels = tmp_path / "pool" / "labels"
    labels.mkdir(parents=True)
    for index in range(6):
        make_image(images / f"img{index}.png", (index * 20, 1, 1))
        (labels / f"img{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    dataset.split_dataset(images, labels, out_a, schema.STAGE1_CLASSES, val_ratio=0.34, seed=123)
    dataset.split_dataset(images, labels, out_b, schema.STAGE1_CLASSES, val_ratio=0.34, seed=123)

    val_a = sorted(p.name for p in (out_a / "images" / "val").glob("*"))
    val_b = sorted(p.name for p in (out_b / "images" / "val").glob("*"))
    assert val_a == val_b
    assert len(val_a) == 2

def test_import_labels_by_hash_prefers_richest_duplicate_label(tmp_path):
    source_images = tmp_path / "source_images"
    source_labels = tmp_path / "source_labels"
    pool_images = tmp_path / "pool_images"
    source_images.mkdir()
    source_labels.mkdir()
    pool_images.mkdir()
    make_image(source_images / "a_basic.png", (10, 20, 30))
    shutil.copy2(source_images / "a_basic.png", source_images / "b_rich.png")
    shutil.copy2(source_images / "a_basic.png", pool_images / "hash_name.png")
    make_image(source_images / "c_empty.png", (40, 50, 60))
    # a_basic has empty label, b_rich has 2 boxes for the same image content.
    (source_labels / "a_basic.txt").write_text("", encoding="utf-8")
    (source_labels / "b_rich.txt").write_text(
        "0 0.2 0.2 0.1 0.1\n0 0.8 0.8 0.1 0.1\n", encoding="utf-8"
    )

    count = dataset.import_labels_by_hash(
        pool_images, tmp_path / "out_labels", source_images, source_labels
    )

    assert count == 1
    assert (tmp_path / "out_labels" / "hash_name.txt").read_text(encoding="utf-8").strip().splitlines() == [
        "0 0.2 0.2 0.1 0.1",
        "0 0.8 0.8 0.1 0.1",
    ]

def _write_crops_fixture(tmp_path, specs):
    crops_csv = tmp_path / "crops.csv"
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    lines = ["source_image,crop_image,confidence,x1,y1,x2,y2"]
    for index, (source, side) in enumerate(specs):
        name = f"{source}__card_{index:02d}.png"
        make_image(images_dir / name, (index * 7 % 255, 40, 90), size=(side, side))
        lines.append(f"{source},{name},0.9,0,0,{side},{side}")
    crops_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return crops_csv, images_dir


def test_select_crops_round_robin_caps_per_poster_and_skips_tiny(tmp_path):
    specs = (
        [("poster_a.png", 120)] * 5
        + [("poster_b.png", 120)] * 5
        + [("poster_c.png", 120)] * 2
        + [("poster_a.png", 20)] * 3
    )
    crops_csv, images_dir = _write_crops_fixture(tmp_path, specs)

    selected = dataset.select_crops(
        crops_csv, images_dir, tmp_path / "out", limit=6, per_source_limit=2, min_side=48, seed=7
    )

    assert len(selected) == 6
    sources = [row["source_image"] for row in selected]
    assert sources.count("poster_a.png") == 2
    assert sources.count("poster_b.png") == 2
    assert sources.count("poster_c.png") == 2
    copied = sorted(path.name for path in (tmp_path / "out" / "images").glob("*.png"))
    assert copied == sorted(row["crop_image"] for row in selected)
    manifest = list(csv.DictReader((tmp_path / "out" / "selected.csv").open(encoding="utf-8")))
    assert len(manifest) == 6
    # Tiny crops must never be selected.
    assert all(int(row["x2"]) - int(row["x1"]) >= 48 for row in manifest)


def test_select_crops_is_deterministic_for_same_seed(tmp_path):
    specs = [(f"poster_{i}.png", 100) for i in range(4) for _ in range(3)]
    crops_csv, images_dir = _write_crops_fixture(tmp_path, specs)

    first = dataset.select_crops(crops_csv, images_dir, tmp_path / "out_a", limit=6, per_source_limit=2, seed=99)
    second = dataset.select_crops(crops_csv, images_dir, tmp_path / "out_b", limit=6, per_source_limit=2, seed=99)

    assert [row["crop_image"] for row in first] == [row["crop_image"] for row in second]

def test_detect_merchant_recognizes_brands_from_paths():
    assert dataset.detect_merchant(r"C:\\x\\01_indomaret_beli_banyak.jpg") == "indomaret"
    assert dataset.detect_merchant(r"C:\\x\\alfamidi_katalog_alfamidi_promo.jpg") == "alfamidi"
    assert dataset.detect_merchant(r"C:\\x\\promo_alfamart_gantung.jpg") == "alfamart"
    assert dataset.detect_merchant(r"C:\\x\\16_superindo_katalog_halaman_4.jpg") == "superindo"
    assert dataset.detect_merchant(r"C:\\x\\0b3b5747e27eaf77_1.jpg") == "unknown"


def test_collect_pool_filters_target_merchants_records_merchant_and_applies_overrides(tmp_path):
    src_a = tmp_path / "a"
    src_b = tmp_path / "b"
    make_image(src_a / "poster_indomaret.png", (200, 10, 10))
    make_image(src_a / "poster_alfamidi.png", (10, 200, 10))
    make_image(src_a / "poster_alfamart.png", (10, 10, 200))
    make_image(src_a / "16_superindo_katalog.png", (100, 100, 100))
    make_image(src_a / "hashonly_99.png", (30, 60, 90))
    # Same content: unknown hash name in src_a, branded copy in src_b.
    make_image(src_a / "0b3b_shared.png", (1, 2, 3))
    shutil.copy2(src_a / "0b3b_shared.png", (src_b.mkdir() or src_b / "promo_indomaret_halaman_1.png"))

    pool = tmp_path / "pool"
    entries = dataset.collect_pool(
        [src_a, src_b],
        pool,
        merchants=("alfamart", "alfamidi", "indomaret"),
        merchant_overrides={"hashonly_99": "alfamart"},
    )

    merchants = sorted(entry["merchant"] for entry in entries)
    assert merchants == ["alfamart", "alfamart", "alfamidi", "indomaret", "indomaret"]
    assert len(entries) == 5
    assert len(list((pool / "images").glob("*"))) == 5
    manifest = list(csv.DictReader((pool / "manifest.csv").open(encoding="utf-8")))
    assert all("merchant" in row and row["merchant"] != "unknown" for row in manifest)
    assert "superindo" not in {row["merchant"] for row in manifest}
    shared = next(row for row in manifest if "0b3b_shared.png" in row["sources"] and "promo_indomaret_halaman_1.png" in row["sources"])
    assert shared["merchant"] == "indomaret"
