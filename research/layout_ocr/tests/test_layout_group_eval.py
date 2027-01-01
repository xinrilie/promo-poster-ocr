from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from research.layout_ocr import group_eval


def test_poster_id_strips_crop_suffix():
    assert group_eval.poster_id("06540417822ca716__card_02.png") == "06540417822ca716"
    assert group_eval.poster_id(Path("abc__card_01.jpg")) == "abc"
    assert group_eval.poster_id("plain_name.png") == "plain_name"


def test_leakage_report_counts_overlapping_posters_and_items():
    train = ["a__card_01.png", "a__card_02.png", "b__card_01.png"]
    val = ["a__card_03.png", "a__card_04.png", "c__card_01.png"]
    report = group_eval.leakage_report(train, val)
    assert report["train_posters"] == 2
    assert report["val_posters"] == 2
    assert report["overlap_posters"] == ["a"]
    assert report["overlap_poster_count"] == 1
    assert report["val_items"] == 3
    assert report["val_items_in_overlap"] == 2
    assert report["leak_fraction"] == 2 / 3


def test_grouped_split_keeps_all_crops_of_a_poster_in_one_split():
    items = [f"p{p}__card_{c:02d}.png" for p in range(10) for c in range(2)]
    train, val = group_eval.grouped_split(items, val_ratio=0.2, seed=42)
    train_posters = {group_eval.poster_id(n) for n in train}
    val_posters = {group_eval.poster_id(n) for n in val}
    assert train_posters.isdisjoint(val_posters)
    assert sorted(train + val) == sorted(items)
    assert len(val) == 4
    assert len(train) == 16
    train2, val2 = group_eval.grouped_split(items, val_ratio=0.2, seed=42)
    assert (train, val) == (train2, val2)


def test_grouped_split_respects_explicit_val_posters():
    items = [f"p{p}__card_{c:02d}.png" for p in range(5) for c in range(3)]
    train, val = group_eval.grouped_split(items, val_ratio=0.2, seed=42, val_groups=["p2", "p4"])
    assert {group_eval.poster_id(n) for n in val} == {"p2", "p4"}
    assert {group_eval.poster_id(n) for n in train} == {"p0", "p1", "p3"}
    assert sorted(train + val) == sorted(items)


def test_grouped_split_rejects_unknown_val_posters():
    import pytest
    items = ["p1__card_01.png", "p2__card_01.png"]
    with pytest.raises(ValueError, match="poster"):
        group_eval.grouped_split(items, val_groups=["missing"])


def test_split_by_poster_copies_dataset_and_writes_report(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    for poster in ("p1", "p2", "p3", "p4", "p5"):
        for card in ("01", "02"):
            stem = f"{poster}__card_{card}"
            (src / "images" / "train").mkdir(parents=True, exist_ok=True)
            (src / "labels" / "train").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (10, 20, 30)).save(src / "images" / "train" / f"{stem}.png")
            (src / "labels" / "train" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # one existing val crop to make sure both source splits are pooled
    stem = "p5__card_03"
    (src / "images" / "val").mkdir(parents=True, exist_ok=True)
    (src / "labels" / "val").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (10, 20, 30)).save(src / "images" / "val" / f"{stem}.png")
    (src / "labels" / "val" / f"{stem}.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    report = group_eval.split_by_poster(src, out, val_ratio=0.2, seed=42, force=True)
    assert report["total_items"] == 11
    assert report["leakage"]["overlap_poster_count"] == 0
    assert report["val_items"] + report["train_items"] == 11
    assert report["val_items"] > 0 and report["train_items"] > 0
    assert (out / "data.yaml").exists()
    assert report["class_counts"]["val"]["product_name"] + report["class_counts"]["val"].get("normal_price", 0) == report["val_items"]
    assert report["class_counts"]["train"]["product_name"] + report["class_counts"]["val"]["product_name"] == 10
    assert report["class_counts"]["train"].get("normal_price", 0) + report["class_counts"]["val"].get("normal_price", 0) == 1
    assert len(list((out / "images" / "train").glob("*.png"))) == report["train_items"]
    assert len(list((out / "images" / "val").glob("*.png"))) == report["val_items"]
    # rerun without force refuses to overwrite
    import pytest
    with pytest.raises(FileExistsError):
        group_eval.split_by_poster(src, out, val_ratio=0.2, seed=42, force=False)


def test_split_by_poster_honors_explicit_val_posters(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    for poster in ("p1", "p2", "p3", "p4"):
        (src / "images" / "train").mkdir(parents=True, exist_ok=True)
        (src / "labels" / "train").mkdir(parents=True, exist_ok=True)
        stem = f"{poster}__card_01"
        Image.new("RGB", (16, 16)).save(src / "images" / "train" / f"{stem}.png")
        (src / "labels" / "train" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    report = group_eval.split_by_poster(
        src, out, val_ratio=0.2, seed=42, force=True, val_posters=["p2", "p4"]
    )
    assert report["val_posters"] == ["p2", "p4"]
    assert report["train_posters"] == ["p1", "p3"]
    assert report["leakage"]["overlap_poster_count"] == 0
    assert sorted(p.name for p in (out / "images" / "val").glob("*.png")) == [
        "p2__card_01.png",
        "p4__card_01.png",
    ]


def test_group_eval_cli_check_reports_leakage(tmp_path, capsys):
    src = tmp_path / "src"
    for split, names in (("train", ["p1__card_01"]), ("val", ["p1__card_02", "p2__card_01"])):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        for stem in names:
            Image.new("RGB", (16, 16)).save(src / "images" / split / f"{stem}.png")
            (src / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")
    code = group_eval.main(["check", "--data-root", str(src)])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["val_items_in_overlap"] == 1
    assert report["leak_fraction"] == 0.5
