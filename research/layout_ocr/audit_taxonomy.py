"""Read-only taxonomy audit for Stage-2 YOLO labels.

Checks label geometry against TAXONOMY.md rules and writes a lightweight
report (JSON + Markdown + optional overlays). Never modifies label files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

from .schema import STAGE2_CLASSES

BADGE_CLASSES = frozenset({"discount_badge", "promo_badge", "bundle_badge"})
PRICE_CLASSES = frozenset({"normal_price", "promo_price"})
SEVERITIES = ("high", "medium", "review")
SEVERITY_COLOR = {"high": (220, 38, 38), "medium": (234, 120, 20), "review": (37, 99, 235)}
MIN_DUPLICATE_IOU = 0.8
MIN_CONTAINMENT = 0.9
MIN_UNIT_PRICE_OVERLAP = 0.05
BADGE_IN_IMAGE_CONTAINMENT = 0.8
# Retail badge outside packaging whose bbox still falls inside a diagonal product_image bbox.
DEFAULT_ALLOWED_IMAGE_OVERLAPS = frozenset({
    ("c87e937cdc241866__card_09", "promo_badge"),
})
PRICE_TALL_FACTOR = 2.0
UNIT_LABEL_MAX_WIDTH = 0.8
UNIT_LABEL_MAX_HEIGHT = 0.2
MIN_UNIT_NAME_OVERLAP = 0.5


@dataclass(frozen=True)
class AuditBox:
    crop: str
    class_id: int
    class_name: str
    cx: float
    cy: float
    w: float
    h: float

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2)

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def xyxy_list(self) -> list[float]:
        return [round(value, 6) for value in self.xyxy]


@dataclass(frozen=True)
class MalformedLine:
    line_number: int
    raw: str
    reason: str


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    width = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    return width * height


def _iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    inter = _intersection(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = _area(box_a) + _area(box_b) - inter
    return inter / union if union > 0 else 0.0


def _containment(inner: Sequence[float], outer: Sequence[float]) -> float:
    area = _area(inner)
    if area <= 0:
        return 0.0
    return _intersection(inner, outer) / area


def parse_label_file(
    path: str | Path, classes: Sequence[str] = STAGE2_CLASSES
) -> tuple[list[AuditBox], list[MalformedLine]]:
    """Parse a YOLO txt label file, separating malformed lines."""
    path = Path(path)
    crop = path.stem
    boxes: list[AuditBox] = []
    malformed: list[MalformedLine] = []
    if not path.exists():
        return boxes, malformed
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            malformed.append(MalformedLine(line_number, raw, "wrong_column_count"))
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(value) for value in parts[1:])
        except ValueError:
            malformed.append(MalformedLine(line_number, raw, "non_numeric"))
            continue
        if not all(math.isfinite(value) for value in (cx, cy, w, h)):
            malformed.append(MalformedLine(line_number, raw, "non_numeric"))
            continue
        if not 0 <= class_id < len(classes):
            malformed.append(MalformedLine(line_number, raw, "class_id_out_of_range"))
            continue
        if w <= 0 or h <= 0:
            malformed.append(MalformedLine(line_number, raw, "non_positive_size"))
            continue
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, w, h)):
            malformed.append(MalformedLine(line_number, raw, "coords_out_of_range"))
            continue
        boxes.append(AuditBox(crop, class_id, classes[class_id], cx, cy, w, h))
    return boxes, malformed


def load_labels(
    labels_dir: str | Path, classes: Sequence[str] = STAGE2_CLASSES
) -> tuple[dict[str, list[AuditBox]], dict[str, list[MalformedLine]]]:
    labels_path = Path(labels_dir)
    boxes_by_crop: dict[str, list[AuditBox]] = {}
    malformed_by_crop: dict[str, list[MalformedLine]] = {}
    for path in sorted(labels_path.glob("*.txt")):
        boxes, malformed = parse_label_file(path, classes)
        boxes_by_crop[path.stem] = boxes
        if malformed:
            malformed_by_crop[path.stem] = malformed
    return boxes_by_crop, malformed_by_crop


def load_manifest(path: str | Path) -> list[str]:
    """Load crop names from selected.csv (crop_image column) or a text list."""
    manifest_path = Path(path)
    text = manifest_path.read_text(encoding="utf-8")
    if manifest_path.suffix.lower() == ".csv":
        reader = csv.DictReader(text.splitlines())
        names = []
        for row in reader:
            value = str(row.get("crop_image") or "").strip()
            if value:
                names.append(Path(value).stem)
        return names
    return [Path(line.strip()).stem for line in text.splitlines() if line.strip()]


def _normalize_manifest(manifest: Iterable[str] | None) -> set[str] | None:
    if manifest is None:
        return None
    return {Path(str(name).strip()).stem for name in manifest if str(name).strip()}


def _issue(
    crop: str,
    rule: str,
    severity: str,
    classes: Sequence[str] | None = None,
    boxes: Sequence[Sequence[float]] | None = None,
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "crop": crop,
        "rule": rule,
        "severity": severity,
        "classes": list(classes or []),
        "boxes": [[round(float(v), 6) for v in box] for box in (boxes or [])],
        "detail": detail or {},
    }


def audit_labels(
    labels_dir: str | Path,
    manifest: Iterable[str] | None = None,
    classes: Sequence[str] = STAGE2_CLASSES,
    allowed_image_overlaps: Iterable[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Audit all YOLO label files without modifying them."""
    boxes_by_crop, malformed_by_crop = load_labels(labels_dir, classes)
    manifest_set = _normalize_manifest(manifest)
    allowed_overlaps = (
        DEFAULT_ALLOWED_IMAGE_OVERLAPS
        if allowed_image_overlaps is None
        else frozenset((str(crop), str(cls)) for crop, cls in allowed_image_overlaps)
    )
    issues: list[dict[str, Any]] = []
    crop_rules: dict[str, set[str]] = {crop: set() for crop in boxes_by_crop}

    def add(issue: dict[str, Any]) -> None:
        issues.append(issue)
        crop_rules.setdefault(issue["crop"], set()).add(issue["rule"])

    all_boxes = [box for boxes in boxes_by_crop.values() for box in boxes]
    class_counts = Counter(box.class_name for box in all_boxes)
    price_medians: dict[str, float] = {}
    for price_class in PRICE_CLASSES:
        heights = sorted(box.h for box in all_boxes if box.class_name == price_class)
        if heights:
            price_medians[price_class] = median(heights)

    for crop, lines in sorted(malformed_by_crop.items()):
        for line in lines:
            add(
                _issue(
                    crop,
                    "malformed_label",
                    "high",
                    detail={"line_number": line.line_number, "reason": line.reason, "raw": line.raw},
                )
            )

    for crop, boxes in sorted(boxes_by_crop.items()):
        for index, first in enumerate(boxes):
            for second in boxes[index + 1:]:
                box_a, box_b = first.xyxy, second.xyxy
                if first.class_name == second.class_name:
                    iou = _iou(box_a, box_b)
                    containment = max(_containment(box_a, box_b), _containment(box_b, box_a))
                    if iou >= MIN_DUPLICATE_IOU or containment >= MIN_CONTAINMENT:
                        add(
                            _issue(
                                crop,
                                "duplicate_box",
                                "high",
                                classes=[first.class_name, second.class_name],
                                boxes=[first.xyxy, second.xyxy],
                                detail={"iou": round(iou, 4), "containment": round(containment, 4)},
                            )
                        )
                is_unit_price = (
                    (first.class_name == "unit_label" and second.class_name in PRICE_CLASSES)
                    or (second.class_name == "unit_label" and first.class_name in PRICE_CLASSES)
                )
                if is_unit_price:
                    unit = first if first.class_name == "unit_label" else second
                    price = second if unit is first else first
                    inter = _intersection(unit.xyxy, price.xyxy)
                    overlap_of_unit = inter / unit.area if unit.area > 0 else 0.0
                    overlap_of_price = inter / price.area if price.area > 0 else 0.0
                    if overlap_of_unit >= MIN_UNIT_PRICE_OVERLAP:
                        add(
                            _issue(
                                crop,
                                "unit_label_price_overlap",
                                "high",
                                classes=["unit_label", price.class_name],
                                boxes=[unit.xyxy, price.xyxy],
                                detail={
                                    "overlap_of_unit": round(overlap_of_unit, 4),
                                    "overlap_of_price": round(overlap_of_price, 4),
                                    "iou": round(_iou(unit.xyxy, price.xyxy), 4),
                                    "contains_price": overlap_of_price >= 0.9,
                                },
                            )
                        )
                image_box = first if first.class_name == "product_image" else (
                    second if second.class_name == "product_image" else None
                )
                other_box = second if image_box is first else first
                if image_box is not None and other_box.class_name != "product_image":
                    containment = _containment(other_box.xyxy, image_box.xyxy)
                    if containment >= BADGE_IN_IMAGE_CONTAINMENT:
                        if other_box.class_name in BADGE_CLASSES:
                            if (crop, other_box.class_name) not in allowed_overlaps:
                                add(
                                    _issue(
                                        crop,
                                        "badge_in_product_image",
                                        "medium",
                                        classes=["product_image", other_box.class_name],
                                        boxes=[image_box.xyxy, other_box.xyxy],
                                        detail={"containment": round(containment, 4)},
                                    )
                                )
                        else:
                            add(
                                _issue(
                                    crop,
                                    "label_in_product_image",
                                    "medium",
                                    classes=["product_image", other_box.class_name],
                                    boxes=[image_box.xyxy, other_box.xyxy],
                                    detail={"containment": round(containment, 4)},
                                )
                            )
                is_unit_name = (
                    (first.class_name == "unit_label" and second.class_name == "product_name")
                    or (second.class_name == "unit_label" and first.class_name == "product_name")
                )
                if is_unit_name:
                    unit = first if first.class_name == "unit_label" else second
                    name = second if unit is first else first
                    inter = _intersection(unit.xyxy, name.xyxy)
                    overlap_of_unit = inter / unit.area if unit.area > 0 else 0.0
                    if overlap_of_unit >= MIN_UNIT_NAME_OVERLAP:
                        add(
                            _issue(
                                crop,
                                "unit_label_overlap_name",
                                "medium",
                                classes=["unit_label", "product_name"],
                                boxes=[unit.xyxy, name.xyxy],
                                detail={
                                    "overlap_of_unit": round(overlap_of_unit, 4),
                                    "overlap_of_name": round(
                                        inter / name.area if name.area > 0 else 0.0, 4
                                    ),
                                },
                            )
                        )

        for box in boxes:
            if box.class_name == "unit_label" and (
                box.w >= UNIT_LABEL_MAX_WIDTH or box.h >= UNIT_LABEL_MAX_HEIGHT
            ):
                add(
                    _issue(
                        crop,
                        "unit_label_oversized",
                        "medium",
                        classes=[box.class_name],
                        boxes=[box.xyxy],
                        detail={"width": round(box.w, 4), "height": round(box.h, 4)},
                    )
                )
            if box.class_name in PRICE_CLASSES:
                base = price_medians.get(box.class_name)
                if base and base > 0 and box.h >= base * PRICE_TALL_FACTOR:
                    add(
                        _issue(
                            crop,
                            "price_too_tall",
                            "medium",
                            classes=[box.class_name],
                            boxes=[box.xyxy],
                            detail={
                                "height": round(box.h, 4),
                                "class_median": round(base, 4),
                                "ratio": round(box.h / base, 3),
                            },
                        )
                    )

        if not boxes:
            add(_issue(crop, "crop_no_labels", "review"))
        elif "product_image" not in {box.class_name for box in boxes}:
            if any(box.class_name in ({"product_name"} | PRICE_CLASSES) for box in boxes):
                add(_issue(crop, "missing_product_image", "review"))
        if manifest_set is not None and crop not in manifest_set:
            add(_issue(crop, "label_not_in_manifest", "review"))

    if manifest_set is not None:
        for crop in sorted(manifest_set - set(boxes_by_crop)):
            add(_issue(crop, "missing_label_file", "review"))

    issues.sort(key=lambda item: (SEVERITIES.index(item["severity"]), item["crop"], item["rule"]))
    issue_counts = Counter(item["rule"] for item in issues)
    crops: dict[str, dict[str, Any]] = {}
    for crop in sorted(set(boxes_by_crop) | (manifest_set or set())):
        boxes = boxes_by_crop.get(crop, [])
        rules = sorted(crop_rules.get(crop, set()))
        severities = [item["severity"] for item in issues if item["crop"] == crop]
        max_severity = min(severities, key=SEVERITIES.index) if severities else None
        crops[crop] = {
            "box_count": len(boxes),
            "class_counts": dict(Counter(box.class_name for box in boxes)),
            "rules": rules,
            "max_severity": max_severity,
        }

    return {
        "summary": {
            "labels_dir": str(Path(labels_dir)),
            "labels_total": len(boxes_by_crop),
            "manifest_total": len(manifest_set) if manifest_set is not None else None,
            "box_total": len(all_boxes),
            "class_counts": {name: class_counts.get(name, 0) for name in classes},
            "issue_counts": dict(sorted(issue_counts.items())),
            "issues_by_severity": {
                severity: sum(1 for item in issues if item["severity"] == severity)
                for severity in SEVERITIES
            },
            "crops_flagged": len({item["crop"] for item in issues}),
            "crops_with_high": len(
                {item["crop"] for item in issues if item["severity"] == "high"}
            ),
        },
        "issues": issues,
        "crops": crops,
    }


def _format_detail(detail: dict[str, Any]) -> str:
    return ", ".join(f"{key}={value}" for key, value in detail.items()) if detail else ""


def write_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """Write report.json and REPORT.md into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = report["summary"]
    issues = report["issues"]
    lines = [
        "# Audit taksonomi label Stage-2 (read-only)",
        "",
        f"Input: `{summary['labels_dir']}` — {summary['labels_total']} file label, "
        f"{summary['box_total']} box valid, manifest "
        f"{summary['manifest_total'] if summary['manifest_total'] is not None else '-'} crop.",
        "Aturan: `research/layout_ocr/benchmarks/annotation_pilot_v1/TAXONOMY.md`.",
        "",
        "## Ringkasan aturan",
        "",
        "| Rule | Severity | Jumlah | Crop |",
        "| --- | --- | ---: | ---: |",
    ]
    by_rule: dict[str, list[dict[str, Any]]] = {}
    for item in issues:
        by_rule.setdefault(item["rule"], []).append(item)
    rule_severity = {item["rule"]: item["severity"] for item in issues}
    for rule, count in summary["issue_counts"].items():
        crops_affected = len({item["crop"] for item in by_rule.get(rule, [])})
        lines.append(f"| `{rule}` | {rule_severity[rule]} | {count} | {crops_affected} |")
    if not issues:
        lines.append("| - | - | 0 | 0 |")

    lines.extend(["", "## Rekap kelas", "", "| Class | Box |", "| --- | ---: |"])
    for name, count in summary["class_counts"].items():
        lines.append(f"| `{name}` | {count} |")

    for severity in SEVERITIES:
        group = [item for item in issues if item["severity"] == severity]
        if not group:
            continue
        title = {"high": "Temuan high (perbaiki dulu)", "medium": "Temuan medium (cek visual)", "review": "Temuan review"}[severity]
        lines.extend(["", f"## {title}", ""])
        for item in group:
            classes = "/".join(item["classes"]) if item["classes"] else "-"
            detail = _format_detail(item["detail"])
            boxes = " ".join(str([int(round(v * 1000)) / 1000 for v in box]) for box in item["boxes"])
            suffix = f" — {detail}" if detail else ""
            suffix += f" — box {boxes}" if boxes else ""
            lines.append(f"- `{item['crop']}` — `{item['rule']}` ({classes}){suffix}")

    md_path = out_path / "REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def render_overlays(
    report: dict[str, Any],
    labels_dir: str | Path,
    images_dir: str | Path,
    out_dir: str | Path,
    classes: Sequence[str] = STAGE2_CLASSES,
) -> list[Path]:
    """Render overlays for crops with high/medium findings."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return []
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    images_path = Path(images_dir)
    boxes_by_crop, _ = load_labels(labels_dir, classes)
    flagged = sorted(
        {
            item["crop"]
            for item in report["issues"]
            if item["severity"] in ("high", "medium")
        }
    )
    palette = {
        "product_name": (22, 163, 74),
        "product_image": (100, 116, 139),
        "normal_price": (147, 51, 234),
        "promo_price": (219, 39, 119),
        "unit_label": (14, 165, 233),
        "discount_badge": (234, 88, 12),
        "promo_badge": (202, 138, 4),
        "bundle_badge": (8, 145, 178),
    }
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    written: list[Path] = []
    for crop in flagged:
        image_path = next(
            (
                images_path / f"{crop}.{ext}"
                for ext in ("png", "jpg", "jpeg", "webp", "bmp")
                if (images_path / f"{crop}.{ext}").exists()
            ),
            None,
        )
        if image_path is None:
            continue
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        draw = ImageDraw.Draw(image)

        def to_px(box: Sequence[float]) -> tuple[int, int, int, int]:
            x1, y1, x2, y2 = box
            return (
                int(round(max(0.0, min(1.0, x1)) * width)),
                int(round(max(0.0, min(1.0, y1)) * height)),
                int(round(max(0.0, min(1.0, x2)) * width)),
                int(round(max(0.0, min(1.0, y2)) * height)),
            )

        for box in boxes_by_crop.get(crop, []):
            color = palette.get(box.class_name, (71, 85, 105))
            draw.rectangle(to_px(box.xyxy), outline=color, width=1)
            if font is not None:
                px = to_px(box.xyxy)
                draw.text((px[0] + 2, max(0, px[1] - 11)), box.class_name, fill=color, font=font)
        for item in report["issues"]:
            if item["crop"] != crop or item["severity"] not in ("high", "medium"):
                continue
            color = SEVERITY_COLOR[item["severity"]]
            for box in item["boxes"]:
                px = to_px(box)
                draw.rectangle(px, outline=color, width=2)
                if font is not None:
                    draw.text((px[0] + 2, px[1] + 2), item["rule"], fill=color, font=font)
        target = out_path / f"{crop}.png"
        image.save(target)
        written.append(target)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit label Stage-2 terhadap TAXONOMY.md (read-only)")
    parser.add_argument(
        "--labels-dir",
        default="research/layout_ocr/data/stage2/labels_src",
        help="Folder label YOLO .txt",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Opsional: selected.csv (kolom crop_image) atau daftar crop per baris",
    )
    parser.add_argument("--images-dir", default=None, help="Folder gambar crop untuk overlay high/medium")
    parser.add_argument("--out", default="hasil/taxonomy_audit", help="Folder output laporan")
    parser.add_argument("--no-overlays", action="store_true", help="Jangan render overlay PNG")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest) if args.manifest else None
    report = audit_labels(args.labels_dir, manifest=manifest)
    out_dir = Path(args.out)
    json_path, md_path = write_report(report, out_dir)
    overlays: list[Path] = []
    if not args.no_overlays and args.images_dir:
        overlays = render_overlays(report, args.labels_dir, args.images_dir, out_dir / "overlays")
    summary = report["summary"]
    print(f"Audit selesai: {summary['labels_total']} file, {summary['box_total']} box")
    print("Temuan:", summary["issue_counts"])
    print(f"Laporan: {json_path} , {md_path}")
    print(f"Overlay: {len(overlays)} PNG di {out_dir / 'overlays'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
