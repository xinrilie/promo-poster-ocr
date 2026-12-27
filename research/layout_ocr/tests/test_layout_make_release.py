from __future__ import annotations

import json
import zipfile

from research.layout_ocr import make_release


def _make_stage(root, stage, labels_txt):
    for split in ("train", "val"):
        (root / stage / "images" / split).mkdir(parents=True)
        (root / stage / "labels" / split).mkdir(parents=True)
        (root / stage / "images" / split / f"{split}.png").write_bytes(b"\x89PNG")
        (root / stage / "labels" / split / f"{split}.txt").write_text(labels_txt, encoding="utf-8")


def test_build_dataset_zip_portable_yaml_and_metadata(tmp_path):
    data = tmp_path / "data"
    _make_stage(data, "stage1", "0 0.5 0.5 0.2 0.2\n")
    _make_stage(data, "stage2", "3 0.5 0.5 0.2 0.2\n")

    out = make_release.build_dataset_zip(tmp_path / "out", "v9.9.9", data)

    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        prefix = "promo_poster_ocr_dataset_v9.9.9"
        assert f"{prefix}/stage1/images/train/train.png" in names
        assert f"{prefix}/stage2/labels/val/val.txt" in names
        yaml_text = zf.read(f"{prefix}/stage2/data.yaml").decode()
        assert "path: ." in yaml_text
        assert "nc: 8" in yaml_text
        meta = json.loads(zf.read(f"{prefix}/metadata.json"))
        assert meta["version"] == "9.9.9"
        assert meta["box_counts"]["stage2"]["promo_price"] == 2
        assert meta["total_boxes"] == 4


def test_build_weights_zip_only_when_weights_exist(tmp_path):
    assert make_release.build_weights_zip(tmp_path / "out", "v1", tmp_path / "none") is None

    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "stage1_best.pt").write_bytes(b"w" * 10)
    out = make_release.build_weights_zip(tmp_path / "out", "v1", weights)
    with zipfile.ZipFile(out) as zf:
        assert "promo_poster_ocr_weights_v1/stage1_best.pt" in zf.namelist()
        meta = json.loads(zf.read("promo_poster_ocr_weights_v1/metadata.json"))
        assert meta["files"]["stage1_best.pt"] == 10
