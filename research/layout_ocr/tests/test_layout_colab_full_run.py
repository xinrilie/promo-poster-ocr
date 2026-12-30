from __future__ import annotations

import hashlib
import zipfile

import pytest

from research.layout_ocr.colab import colab_full_run as runner


def test_release_asset_url():
    assert runner.release_asset_url("owner/repo", "v0.4.1", "asset.zip") == (
        "https://github.com/owner/repo/releases/download/v0.4.1/asset.zip"
    )


def test_verify_asset_accepts_matching_and_rejects_tampered(tmp_path):
    path = tmp_path / "asset.bin"
    payload = b"promo-poster-ocr"
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    runner.verify_asset(path, len(payload), digest)
    with pytest.raises(ValueError, match="Ukuran"):
        runner.verify_asset(path, len(payload) + 1, digest)
    with pytest.raises(ValueError, match="SHA-256"):
        runner.verify_asset(path, len(payload), "0" * 64)


def test_find_stage_root_and_weight_in_release_extract(tmp_path):
    extract = tmp_path / "dataset"
    stage2 = extract / "promo_poster_ocr_dataset_v0.4.1" / "stage2"
    stage2.mkdir(parents=True)
    (stage2 / "data.yaml").write_text("path: .\n", encoding="utf-8")
    assert runner.find_stage_root(extract, "stage2") == stage2

    weights = tmp_path / "weights"
    inner = weights / "promo_poster_ocr_weights_v0.4.1"
    inner.mkdir(parents=True)
    (inner / "stage2_best.pt").write_bytes(b"x")
    (inner / "stage1_best.pt").write_bytes(b"y")
    assert runner.find_weight(weights, "stage2_best.pt") == inner / "stage2_best.pt"


def test_extract_zip_skips_non_empty_dir(tmp_path):
    archive_path = tmp_path / "a.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("root/file.txt", "hello")
    out = tmp_path / "out"
    runner.extract_zip(archive_path, out)
    assert (out / "root" / "file.txt").read_text(encoding="utf-8") == "hello"
    (out / "root" / "file.txt").write_text("changed", encoding="utf-8")
    runner.extract_zip(archive_path, out)
    assert (out / "root" / "file.txt").read_text(encoding="utf-8") == "changed"
