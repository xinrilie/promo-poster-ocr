"""Poster-grouped split and leakage checks for honest Stage-2 evaluation."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Callable, Sequence, TypeVar

from . import schema
from .dataset import IMAGE_SUFFIXES

T = TypeVar("T")


def poster_id(name: str | Path) -> str:
    """Return the source poster id from a crop name such as poster__card_01.png."""
    raw = str(name)
    stem = Path(raw).stem if Path(raw).suffix else raw
    return stem.split("__", 1)[0]


def leakage_report(train_names: Sequence[str | Path], val_names: Sequence[str | Path]) -> dict:
    """Report how many val crops come from posters that also appear in train."""
    train_posters = {poster_id(name) for name in train_names}
    val_list = [poster_id(name) for name in val_names]
    val_posters = set(val_list)
    overlap = sorted(train_posters & val_posters)
    overlap_items = sum(1 for poster in val_list if poster in train_posters)
    return {
        "train_posters": len(train_posters),
        "val_posters": len(val_posters),
        "overlap_posters": overlap,
        "overlap_poster_count": len(overlap),
        "val_items": len(val_list),
        "val_items_in_overlap": overlap_items,
        "leak_fraction": (overlap_items / len(val_list)) if val_list else 0.0,
    }


def grouped_split(
    items: Sequence[T],
    *,
    key: Callable[[T], str] = poster_id,
    val_ratio: float = 0.2,
    seed: int = 42,
    val_groups: Sequence[str] | None = None,
) -> tuple[list[T], list[T]]:
    """Split items into train/val while keeping every group intact."""
    if not 0.0 <= float(val_ratio) < 1.0:
        raise ValueError("val_ratio harus di rentang [0, 1)")
    entries = list(items)
    groups: dict[str, list[T]] = {}
    for item in entries:
        groups.setdefault(key(item), []).append(item)
    group_keys = sorted(groups)
    forced_val: set[str] = set()
    if val_groups is not None:
        forced_val = {str(group) for group in val_groups}
        unknown = sorted(forced_val - set(groups))
        if unknown:
            raise ValueError(f"val_groups berisi poster yang tidak ada di data: {unknown}")
        if groups and len(forced_val) >= len(groups):
            raise ValueError("val_groups tidak boleh mencakup semua poster")
    target_val = round(len(entries) * float(val_ratio))
    if float(val_ratio) > 0 and len(group_keys) >= 2:
        target_val = min(max(1, target_val), len(entries) - 1)
    else:
        target_val = 0
    if forced_val:
        val_keys = forced_val
    else:
        shuffled = list(group_keys)
        random.Random(int(seed)).shuffle(shuffled)
        val_keys = set()
        chosen = 0
        for group in shuffled:
            if chosen >= target_val:
                break
            size = len(groups[group])
            if not val_keys or chosen + size <= target_val:
                val_keys.add(group)
                chosen += size
    train = [item for item in entries if key(item) not in val_keys]
    val = [item for item in entries if key(item) in val_keys]
    return train, val


def _split_images(data_root: Path, split: str) -> list[Path]:
    folder = Path(data_root) / "images" / split
    if not folder.exists():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def dataset_leakage(data_root: str | Path) -> dict:
    root = Path(data_root)
    train = [path.name for path in _split_images(root, "train")]
    val = [path.name for path in _split_images(root, "val")]
    return leakage_report(train, val)


def _find_label(data_root: Path, image: Path) -> Path | None:
    for split in ("train", "val"):
        candidate = data_root / "labels" / split / f"{image.stem}.txt"
        if candidate.exists():
            return candidate
    return None


def _class_counts(labels: Sequence[Path], classes: Sequence[str]) -> dict[str, int]:
    counts = {name: 0 for name in classes}
    for label in labels:
        if label is None or not label.exists():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue
            if 0 <= class_id < len(classes):
                counts[classes[class_id]] += 1
    return counts


def split_by_poster(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
    stage: str = "stage2",
    force: bool = False,
    val_posters: Sequence[str] | None = None,
) -> dict:
    """Pool an existing dataset's splits, re-split by poster, and copy files out."""
    src = Path(data_root)
    out = Path(out_dir)
    classes = schema.stage_classes(stage)
    if out.exists() and any(out.iterdir()):
        if not force:
            raise FileExistsError(f"Folder output sudah ada dan tidak kosong: {out}")
        shutil.rmtree(out)
    items: list[dict] = []
    for split in ("train", "val"):
        for image in _split_images(src, split):
            label = _find_label(src, image)
            if label is None:
                continue
            items.append({"image": image, "label": label, "stem": image.stem})
    train, val = grouped_split(
        items,
        key=lambda item: poster_id(item["image"].name),
        val_ratio=val_ratio,
        seed=seed,
        val_groups=val_posters,
    )
    for split_name, split_items in (("train", train), ("val", val)):
        images_out = out / "images" / split_name
        labels_out = out / "labels" / split_name
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        for item in split_items:
            shutil.copy2(item["image"], images_out / item["image"].name)
            shutil.copy2(item["label"], labels_out / f"{item['stem']}.txt")
    schema.write_data_yaml(out / "data.yaml", out, classes)
    train_names = [item["image"].name for item in train]
    val_names = [item["image"].name for item in val]
    return {
        "data_root": str(src),
        "out_dir": str(out),
        "stage": stage,
        "val_ratio": float(val_ratio),
        "seed": int(seed),
        "total_items": len(items),
        "train_items": len(train),
        "val_items": len(val),
        "train_posters": sorted({poster_id(name) for name in train_names}),
        "val_posters": sorted({poster_id(name) for name in val_names}),
        "leakage": leakage_report(train_names, val_names),
        "class_counts": {
            "train": _class_counts([item["label"] for item in train], classes),
            "val": _class_counts([item["label"] for item in val], classes),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Laporkan kebocoran poster antara train dan val")
    check.add_argument("--data-root", type=Path, required=True)
    split = sub.add_parser("split", help="Buat ulang split train/val yang dikelompokkan per poster")
    split.add_argument("--data-root", type=Path, required=True)
    split.add_argument("--out", type=Path, required=True)
    split.add_argument("--val-ratio", type=float, default=0.2)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--stage", default="stage2")
    split.add_argument("--val-posters", default=None, help="Daftar poster val eksplisit, pisahkan dengan koma")
    split.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "check":
        print(json.dumps(dataset_leakage(args.data_root), ensure_ascii=False, indent=2))
        return 0
    val_posters = [part.strip() for part in (args.val_posters or "").split(",") if part.strip()] or None
    report = split_by_poster(
        args.data_root,
        args.out,
        val_ratio=args.val_ratio,
        seed=args.seed,
        stage=args.stage,
        force=args.force,
        val_posters=val_posters,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
