from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from research.layout_ocr import prepare_dataset, run_pipeline


def test_prepare_dataset_cli_pool_import_split_end_to_end(tmp_path):
    src_images = tmp_path / "src_images"
    src_labels = tmp_path / "src_labels"
    src_images.mkdir()
    src_labels.mkdir()
    for index in range(3):
        Image.fromarray(np.full((48, 64, 3), index * 60, dtype=np.uint8)).save(
            src_images / f"img{index}.png"
        )
    for index in range(2):
        (src_labels / f"img{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    pool = tmp_path / "pool"
    assert prepare_dataset.main(["pool", "--source", str(src_images), "--out", str(pool)]) == 0
    assert len(list((pool / "images").glob("*.png"))) == 3

    labels_dir = tmp_path / "stage1_labels"
    assert prepare_dataset.main([
        "import-labels",
        "--pool-images", str(pool / "images"),
        "--labels-out", str(labels_dir),
        "--source-images", str(src_images),
        "--source-labels", str(src_labels),
    ]) == 0
    assert len(list(labels_dir.glob("*.txt"))) == 2

    out = tmp_path / "stage1"
    assert prepare_dataset.main([
        "split",
        "--images", str(pool / "images"),
        "--labels", str(labels_dir),
        "--out", str(out),
        "--stage", "stage1",
        "--val-ratio", "0.5",
        "--seed", "1",
    ]) == 0
    assert (out / "data.yaml").exists()
    assert len(list((out / "images" / "train").glob("*.png"))) == 1
    assert len(list((out / "images" / "val").glob("*.png"))) == 1


def test_run_pipeline_load_bgr_returns_bgr_array(tmp_path):
    path = tmp_path / "rgb.png"
    Image.fromarray(np.array([[[10, 20, 30]]], dtype=np.uint8)).save(path)
    image = run_pipeline.load_bgr(path)
    assert image.shape == (1, 1, 3)
    assert tuple(int(v) for v in image[0, 0]) == (30, 20, 10)
