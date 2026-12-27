"""Shared class taxonomy and YOLO label helpers for the hierarchical OCR research."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import yaml

STAGE1_CLASSES = ("product_card", "header_banner", "footer_info")
STAGE2_CLASSES = (
    "product_name",
    "product_image",
    "normal_price",
    "promo_price",
    "unit_label",
    "discount_badge",
    "promo_badge",
    "bundle_badge",
)
OCR_CLASSES = (
    "product_name",
    "normal_price",
    "promo_price",
    "unit_label",
    "discount_badge",
    "promo_badge",
    "bundle_badge",
)
STAGE_ALIASES = {
    "stage1": STAGE1_CLASSES,
    "card": STAGE1_CLASSES,
    "cards": STAGE1_CLASSES,
    "stage2": STAGE2_CLASSES,
    "element": STAGE2_CLASSES,
    "elements": STAGE2_CLASSES,
}


def stage_classes(stage: str) -> tuple[str, ...]:
    """Return the ordered class list for a stage name or alias."""
    key = str(stage or "").strip().casefold()
    if key not in STAGE_ALIASES:
        raise ValueError(f"Stage tidak dikenal: {stage!r} (pakai stage1/stage2)")
    return STAGE_ALIASES[key]


def clamp_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    """Clamp an xyxy pixel box into the image bounds."""
    x1, y1, x2, y2 = (int(round(float(value))) for value in box)
    x1 = min(max(0, x1), max(0, width))
    y1 = min(max(0, y1), max(0, height))
    x2 = min(max(0, x2), max(0, width))
    y2 = min(max(0, y2), max(0, height))
    return x1, y1, x2, y2


def box_to_yolo(box: Sequence[float], width: int, height: int, class_id: int) -> tuple[int, float, float, float, float]:
    """Convert an xyxy pixel box into YOLO normalized (cls, cx, cy, bw, bh)."""
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("Ukuran gambar harus positif")
    class_id = int(class_id)
    if class_id < 0:
        raise ValueError("class_id tidak boleh negatif")
    x1, y1, x2, y2 = clamp_box(box, int(width), int(height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Box degenerate setelah clamp: {(x1, y1, x2, y2)}")
    return (
        class_id,
        ((x1 + x2) / 2) / width,
        ((y1 + y2) / 2) / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def yolo_to_box(
    class_id: int, cx: float, cy: float, bw: float, bh: float, width: int, height: int
) -> tuple[int, int, int, int, int]:
    """Convert normalized YOLO values back into an xyxy pixel box."""
    x1 = round((cx - bw / 2) * width)
    y1 = round((cy - bh / 2) * height)
    x2 = round((cx + bw / 2) * width)
    y2 = round((cy + bh / 2) * height)
    return int(class_id), int(x1), int(y1), int(x2), int(y2)


def load_yolo_labels(path: Path, num_classes: int) -> list[tuple[int, float, float, float, float]]:
    """Load valid label rows from a YOLO txt file, skipping malformed lines."""
    path = Path(path)
    if not path.exists():
        return []
    rows: list[tuple[int, float, float, float, float]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, bw, bh = (float(value) for value in parts[1:])
        except ValueError:
            continue
        if not 0 <= class_id < num_classes:
            continue
        if bw <= 0 or bh <= 0:
            continue
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, bw, bh)):
            continue
        rows.append((class_id, cx, cy, bw, bh))
    return rows


def save_yolo_labels(path: Path, rows: Iterable[Sequence[float]]) -> Path:
    """Write YOLO label rows to a txt file, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        class_id, cx, cy, bw, bh = row
        lines.append(f"{int(class_id)} {float(cx):.6f} {float(cy):.6f} {float(bw):.6f} {float(bh):.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def write_data_yaml(path: Path, dataset_dir: Path, classes: Sequence[str]) -> Path:
    """Write an Ultralytics data.yaml for a split dataset directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(Path(dataset_dir).resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": {index: name for index, name in enumerate(classes)},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
