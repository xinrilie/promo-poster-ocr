"""Dataset pool, label import, and train/val split helpers for layout OCR."""
from __future__ import annotations

import csv
import hashlib
import random
import shutil
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

from . import schema

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MANIFEST_FIELDS = ["sha256", "filename", "width", "height", "size_bytes", "sources", "merchant"]
MERCHANT_KEYWORDS = (
    ("alfamart", ("alfamart", "alfa mart")),
    ("alfamidi", ("alfamidi", "alfa midi")),
    ("indomaret", ("indomaret", "indo maret")),
    ("superindo", ("superindo", "super indo")),
)
TARGET_MERCHANTS = ("alfamart", "alfamidi", "indomaret")


def detect_merchant(*texts: str) -> str:
    """Detect retail merchant from file/folder names, or `unknown`."""
    haystack = " ".join(str(text) for text in texts if text).casefold()
    for merchant, keywords in MERCHANT_KEYWORDS:
        if any(keyword in haystack for keyword in keywords):
            return merchant
    return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_pool(
    source_dirs: Iterable[Path],
    out_dir: Path,
    *,
    merchants: Iterable[str] | None = None,
    merchant_overrides: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Copy unique readable images from source dirs into one content-addressed pool.

    Each manifest row carries a `merchant` tag detected from file/folder names
    (or `unknown`). Pass `merchants` to keep only selected merchants and
    `merchant_overrides` (keyed by sha256 prefix, filename stem or filename)
    to tag hash-named files such as `0b3b5747e27eaf77_1.jpg`.
    """
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    allowed = {str(merchant).casefold() for merchant in merchants} if merchants is not None else None
    overrides = {
        str(key).casefold(): str(value).casefold()
        for key, value in (merchant_overrides or {}).items()
    }
    entries: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for raw_source in source_dirs:
        source_dir = Path(raw_source)
        if not source_dir.exists():
            continue
        if source_dir.is_file():
            files = [source_dir] if source_dir.suffix.lower() in IMAGE_SUFFIXES else []
        else:
            files = sorted(
                path for path in source_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        for path in files:
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height = image.size
            except Exception:
                continue
            digest = sha256_file(path)
            merchant = (
                overrides.get(digest.casefold())
                or overrides.get(digest[:16].casefold())
                or overrides.get(path.stem.casefold())
                or overrides.get(path.name.casefold())
                or detect_merchant(str(path))
            )
            if digest in entries:
                entry = entries[digest]
                current = entry["sources"]
                if str(path) not in current.split(";"):
                    entry["sources"] = f"{current};{path}"
                if entry["merchant"] == "unknown" and merchant != "unknown":
                    entry["merchant"] = merchant
                continue
            entries[digest] = {
                "sha256": digest,
                "filename": f"{digest[:16]}{path.suffix.lower()}",
                "width": str(width),
                "height": str(height),
                "size_bytes": str(path.stat().st_size),
                "sources": str(path),
                "merchant": merchant,
                "_source_path": str(path),
            }
            order.append(digest)
    selected = [
        digest for digest in order
        if allowed is None or entries[digest]["merchant"] in allowed
    ]
    for digest in selected:
        entry = entries[digest]
        shutil.copy2(entry["_source_path"], images_dir / entry["filename"])
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for digest in selected:
            row = {field: entries[digest][field] for field in MANIFEST_FIELDS}
            writer.writerow(row)
    return [{field: entries[digest][field] for field in MANIFEST_FIELDS} for digest in selected]


def _hash_index(images_dir: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    if not images_dir.exists():
        return index
    for path in sorted(images_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            try:
                index.setdefault(sha256_file(path), []).append(path)
            except OSError:
                continue
    return index


def _richest_label(paths: Sequence[Path], source_labels_dir: Path) -> Path | None:
    """Pick the non-empty label with the most boxes among duplicate source images."""
    best: Path | None = None
    best_score = 0
    for source_image in paths:
        label_path = source_labels_dir / f"{source_image.stem}.txt"
        if not label_path.exists():
            continue
        lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) > best_score:
            best_score = len(lines)
            best = label_path
    return best


def import_labels_by_hash(
    pool_images_dir: Path,
    target_labels_dir: Path,
    source_images_dir: Path,
    source_labels_dir: Path,
) -> int:
    """Import existing YOLO labels by matching image content hash across renamed files.

    When several source images share the same content hash (e.g. an older sparse
    annotation and a newer complete one), the label with the most boxes wins.
    """
    source_labels_dir = Path(source_labels_dir)
    source_images = _hash_index(Path(source_images_dir))
    pool_images_dir = Path(pool_images_dir)
    target_labels_dir = Path(target_labels_dir)
    target_labels_dir.mkdir(parents=True, exist_ok=True)
    if not pool_images_dir.exists():
        return 0
    best_labels: dict[str, Path] = {}
    for digest, paths in source_images.items():
        label_path = _richest_label(sorted(paths, key=lambda path: path.name), source_labels_dir)
        if label_path is not None:
            best_labels[digest] = label_path
    imported = 0
    for image_path in sorted(pool_images_dir.iterdir()):
        if not (image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES):
            continue
        label_path = best_labels.get(sha256_file(image_path))
        if label_path is None:
            continue
        content = label_path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        (target_labels_dir / f"{image_path.stem}.txt").write_text(content + "\n", encoding="utf-8")
        imported += 1
    return imported


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    classes: Sequence[str],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, int]:
    """Split labelled images into train/val YOLO folders and write data.yaml."""
    if not 0.0 <= float(val_ratio) < 1.0:
        raise ValueError("val_ratio harus di rentang [0, 1)")
    images_dir, labels_dir, out_dir = Path(images_dir), Path(labels_dir), Path(out_dir)
    items: list[tuple[Path, Path]] = []
    skipped = 0
    for image in sorted(images_dir.iterdir()) if images_dir.exists() else []:
        if not (image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES):
            continue
        label = labels_dir / f"{image.stem}.txt"
        if not label.exists() or not label.read_text(encoding="utf-8").strip():
            skipped += 1
            continue
        items.append((image, label))
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    val_count = round(len(shuffled) * float(val_ratio))
    if val_count == 0 and len(shuffled) >= 2 and float(val_ratio) > 0:
        val_count = 1
    if len(shuffled) >= 2:
        val_count = min(val_count, len(shuffled) - 1)
    else:
        val_count = 0
    splits = {"val": shuffled[:val_count], "train": shuffled[val_count:]}
    for split_name, split_items in splits.items():
        images_out = out_dir / "images" / split_name
        labels_out = out_dir / "labels" / split_name
        shutil.rmtree(images_out, ignore_errors=True)
        shutil.rmtree(labels_out, ignore_errors=True)
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        for image, label in split_items:
            shutil.copy2(image, images_out / image.name)
            shutil.copy2(label, labels_out / label.name)
    schema.write_data_yaml(out_dir / "data.yaml", out_dir, classes)
    return {
        "total": len(items),
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "skipped_unlabelled": skipped,
    }

def select_crops(
    crops_csv: Path,
    crops_images_dir: Path,
    out_dir: Path,
    *,
    limit: int = 500,
    per_source_limit: int = 15,
    min_side: int = 48,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Select a balanced annotation subset of Stage-2 card crops round-robin by poster."""
    crops_csv = Path(crops_csv)
    crops_images_dir = Path(crops_images_dir)
    out_dir = Path(out_dir)
    limit, per_source_limit, min_side = int(limit), int(per_source_limit), int(min_side)
    if limit <= 0 or per_source_limit <= 0:
        raise ValueError("limit dan per_source_limit harus positif")
    if not crops_csv.exists():
        raise FileNotFoundError(f"crops.csv tidak ditemukan: {crops_csv}")
    rng = random.Random(int(seed))
    groups: dict[str, list[dict[str, str]]] = {}
    with crops_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            image_path = crops_images_dir / row.get("crop_image", "")
            if not image_path.is_file():
                continue
            try:
                with Image.open(image_path) as image:
                    width, height = image.size
            except Exception:
                continue
            if width < min_side or height < min_side:
                continue
            groups.setdefault(row.get("source_image", ""), []).append(row)
    posters = sorted(groups)
    rng.shuffle(posters)
    for poster in posters:
        rng.shuffle(groups[poster])
        groups[poster] = groups[poster][:per_source_limit]
    selected: list[dict[str, str]] = []
    while len(selected) < limit:
        progressed = False
        for poster in posters:
            if len(selected) >= limit:
                break
            if groups[poster]:
                selected.append(groups[poster].pop(0))
                progressed = True
        if not progressed:
            break
    out_images = out_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    for row in selected:
        shutil.copy2(crops_images_dir / row["crop_image"], out_images / row["crop_image"])
    fieldnames = list(selected[0].keys()) if selected else [
        "source_image", "crop_image", "confidence", "x1", "y1", "x2", "y2"
    ]
    with (out_dir / "selected.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)
    return selected
