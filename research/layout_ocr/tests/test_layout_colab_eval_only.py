from __future__ import annotations

import zipfile

import pytest

import yaml

from research.layout_ocr.colab import colab_eval_only as runner


def test_resolve_weight_targets_releases_overrides_and_errors(tmp_path, monkeypatch):
    local = tmp_path / "local_weights.zip"
    local.write_bytes(b"zip")
    fetched = tmp_path / "fetched_weights.zip"
    fetched.write_bytes(b"zip")
    calls = []

    def fake_fetch(repo, release, download_dir, kinds):
        calls.append((repo, release, tuple(kinds)))
        return {"assets": {}}, {"weights": fetched}

    targets = runner.resolve_weight_targets(
        ["v0.4.1", "v0.4.2"],
        ["custom=local_weights.zip"],
        repo="owner/repo",
        download_dir=tmp_path,
        fetch_assets=fake_fetch,
        resolve_local=lambda raw: tmp_path / raw,
    )
    assert list(targets) == ["v0.4.1", "v0.4.2", "custom"]
    assert targets["v0.4.1"] == fetched
    assert targets["v0.4.2"] == fetched
    assert targets["custom"] == local
    assert calls == [("owner/repo", "v0.4.1", ("weights",)), ("owner/repo", "v0.4.2", ("weights",))]

    with pytest.raises(FileNotFoundError, match="weights"):
        runner.resolve_weight_targets(
            [], ["missing=nope.zip"], repo="owner/repo", download_dir=tmp_path,
            fetch_assets=fake_fetch, resolve_local=lambda raw: tmp_path / raw,
        )
    with pytest.raises(ValueError, match="duplikat"):
        runner.resolve_weight_targets(
            ["v0.4.1"], ["custom=local_weights.zip", "custom=local_weights.zip"],
            repo="owner/repo", download_dir=tmp_path, fetch_assets=fake_fetch,
            resolve_local=lambda raw: tmp_path / raw,
        )
    with pytest.raises(ValueError, match="NAME=PATH"):
        runner.resolve_weight_targets(
            [], ["bad"], repo="owner/repo", download_dir=tmp_path,
            fetch_assets=fake_fetch, resolve_local=lambda raw: tmp_path / raw,
        )


def test_find_weight_pair_in_extracted_weights(tmp_path):
    root = tmp_path / "weights"
    inner = root / "promo_poster_ocr_weights_v0.4.2"
    inner.mkdir(parents=True)
    (inner / "stage1_best.pt").write_bytes(b"one")
    (inner / "stage2_best.pt").write_bytes(b"two")
    stage1, stage2 = runner.find_weight_pair(root)
    assert stage1 == inner / "stage1_best.pt"
    assert stage2 == inner / "stage2_best.pt"

    (inner / "stage2_best.pt").unlink()
    with pytest.raises(FileNotFoundError, match="stage2_best.pt"):
        runner.find_weight_pair(root)


def test_prepare_stage2_data_yaml_writes_absolute_root(tmp_path):
    stage2 = tmp_path / "stage2"
    (stage2 / "images" / "train").mkdir(parents=True)
    (stage2 / "images" / "val").mkdir(parents=True)
    out = runner.prepare_stage2_data_yaml(stage2, tmp_path / "eval_data.yaml")
    payload = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert payload["path"] == str(stage2.resolve())
    assert payload["train"] == "images/train"
    assert payload["val"] == "images/val"
    assert payload["nc"] == 8
    assert payload["names"][0] == "product_name"
    assert payload["names"][7] == "bundle_badge"


def test_build_summary_compares_targets(tmp_path):
    summary = runner.build_summary(
        dataset_zip=tmp_path / "dataset.zip",
        weight_targets={"v0.4.1": tmp_path / "a.zip", "v0.4.2": tmp_path / "b.zip"},
        split_report={"train_items": 251, "val_items": 74, "val_posters": ["p1"]},
        grouped_leak={"leak_fraction": 0.0},
        results={"v0.4.1": {"stage2_crop": {"map50": 0.9}, "e2e": {"stage2": {"overall": {"f1": 0.4}}}},
                 "v0.4.2": {"stage2_crop": {"map50": 0.8}, "e2e": {"stage2": {"overall": {"f1": 0.5}}}}},
        ocr_overall={"count": 75, "matched": 64, "accuracy": 64 / 75},
    )
    assert summary["dataset_zip"] == str(tmp_path / "dataset.zip")
    assert summary["weight_targets"]["v0.4.1"] == str(tmp_path / "a.zip")
    assert summary["results"]["v0.4.2"]["stage2"]["overall"]["f1"] == 0.5
    assert summary["grouped_split"]["val_items"] == 74
    assert summary["ocr_overall"]["matched"] == 64
    # No hidden weights/training fields required.
    assert "epochs" not in summary
