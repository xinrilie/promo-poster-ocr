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


def test_resolve_assets_uses_local_overrides_without_fetch(tmp_path, monkeypatch):
    dataset_zip = tmp_path / "dataset.zip"
    weights_zip = tmp_path / "weights.zip"
    dataset_zip.write_bytes(b"dataset")
    weights_zip.write_bytes(b"weights")

    def fail_fetch(*args, **kwargs):
        raise AssertionError("fetch_release_assets tidak boleh dipanggil saat lokal override lengkap")

    monkeypatch.setattr(runner, "fetch_release_assets", fail_fetch)
    manifest, paths = runner.resolve_assets(
        "owner/repo",
        "v9.9.9",
        tmp_path / "cache",
        ("dataset", "weights"),
        dataset_zip=dataset_zip,
        weights_zip=weights_zip,
    )
    assert manifest == {}
    assert paths == {"dataset": dataset_zip, "weights": weights_zip}


def test_resolve_assets_fetches_only_missing_kind_and_rejects_missing_local(tmp_path, monkeypatch):
    weights_zip = tmp_path / "weights.zip"
    weights_zip.write_bytes(b"weights")
    fetched = tmp_path / "dataset.zip"
    fetched.write_bytes(b"dataset")
    calls = []

    def fake_fetch(repo, release, download_dir, kinds):
        calls.append((repo, release, tuple(kinds)))
        return {"assets": {"promo_poster_ocr_v0.4.1_dataset.zip": {"bytes": 1}}}, {"dataset": fetched}

    monkeypatch.setattr(runner, "fetch_release_assets", fake_fetch)
    manifest, paths = runner.resolve_assets(
        "owner/repo",
        "v0.4.1",
        tmp_path / "cache",
        ("dataset", "weights"),
        weights_zip=weights_zip,
    )
    assert calls == [("owner/repo", "v0.4.1", ("dataset",))]
    assert manifest["assets"]
    assert paths == {"dataset": fetched, "weights": weights_zip}
    with pytest.raises(FileNotFoundError, match="override"):
        runner.resolve_assets(
            "owner/repo",
            "v0.4.1",
            tmp_path / "cache",
            ("dataset", "weights"),
            dataset_zip=tmp_path / "missing.zip",
            weights_zip=weights_zip,
        )


def test_per_class_metrics_maps_present_classes_and_none_for_absent():
    class FakeBox:
        ap_class_index = [0, 1, 2, 3, 5, 6]
        ap50 = [0.90, 0.80, 0.70, 0.60, 0.95, 0.39]
        ap = [0.80, 0.60, 0.50, 0.40, 0.75, 0.31]
        maps = [0.5] * 8

    names = {
        0: "product_name",
        1: "product_image",
        2: "normal_price",
        3: "promo_price",
        4: "unit_label",
        5: "discount_badge",
        6: "promo_badge",
        7: "bundle_badge",
    }
    map50_95, map50 = runner.per_class_metrics(FakeBox(), names)
    assert map50["product_name"] == {"map50_95": 0.90}
    assert map50["discount_badge"] == {"map50_95": 0.95}
    assert map50["promo_badge"] == {"map50_95": 0.39}
    assert map50["unit_label"] == {"map50_95": None}
    assert map50["bundle_badge"] == {"map50_95": None}
    assert map50_95["product_name"] == {"map50_95": 0.80}
    assert map50_95["discount_badge"] == {"map50_95": 0.75}
    assert map50_95["promo_badge"] == {"map50_95": 0.31}
    assert map50_95["unit_label"] == {"map50_95": None}
    assert map50_95["bundle_badge"] == {"map50_95": None}
