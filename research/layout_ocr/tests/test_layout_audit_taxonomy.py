from __future__ import annotations

import json

from PIL import Image

from research.layout_ocr import audit_taxonomy as audit
from research.layout_ocr.schema import STAGE2_CLASSES


def _yolo(cls: int, cx: float, cy: float, w: float, h: float) -> str:
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _box(cls: int, x1: float, y1: float, x2: float, y2: float) -> str:
    return _yolo(cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def _write_labels(tmp_path, rows: dict[str, list[str]]):
    labels = tmp_path / "labels"
    labels.mkdir()
    for name, lines in rows.items():
        (labels / name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return labels


def test_parse_label_file_reports_malformed_lines(tmp_path):
    path = tmp_path / "crop.txt"
    path.write_text(
        "\n".join(
            [
                _yolo(0, 0.5, 0.5, 0.4, 0.2),  # valid product_name
                "0 0.5 0.5 0.4",  # wrong column count
                "0 abc 0.5 0.4 0.2",  # non numeric
                _yolo(99, 0.5, 0.5, 0.4, 0.2),  # class id out of range
                _yolo(1, 0.5, 0.5, 0.0, 0.2),  # zero width
                _yolo(1, 1.2, 0.5, 0.4, 0.2),  # center out of range
                "",  # blank ignored
            ]
        ),
        encoding="utf-8",
    )
    boxes, malformed = audit.parse_label_file(path)

    assert len(boxes) == 1
    assert boxes[0].class_name == "product_name"
    assert boxes[0].crop == "crop"
    assert [item.reason for item in malformed] == [
        "wrong_column_count",
        "non_numeric",
        "class_id_out_of_range",
        "non_positive_size",
        "coords_out_of_range",
    ]
    assert [item.line_number for item in malformed] == [2, 3, 4, 5, 6]


def test_audit_flags_duplicate_boxes_same_class(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "a.txt": [
                _box(0, 0.1, 0.1, 0.5, 0.3),
                _box(0, 0.105, 0.1, 0.505, 0.305),  # duplicate product_name
                _box(2, 0.6, 0.6, 0.9, 0.7),
                _box(3, 0.6, 0.6, 0.9, 0.7),  # same geometry, different class
            ]
        },
    )
    report = audit.audit_labels(labels)
    dups = [i for i in report["issues"] if i["rule"] == "duplicate_box"]
    assert len(dups) == 1
    assert dups[0]["severity"] == "high"
    assert dups[0]["classes"] == ["product_name", "product_name"]


def test_audit_flags_unit_label_price_overlap(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "overlap.txt": [
                _box(4, 0.10, 0.60, 0.80, 0.75),  # unit_label
                _box(3, 0.10, 0.70, 0.80, 0.85),  # promo_price, 1/3 of unit overlaps
            ],
            "tiny.txt": [
                _box(4, 0.10, 0.60, 0.80, 0.75),
                _box(2, 0.10, 0.745, 0.80, 0.85),  # tiny boundary overlap (<5% unit area)
            ],
        },
    )
    report = audit.audit_labels(labels)
    overlaps = [i for i in report["issues"] if i["rule"] == "unit_label_price_overlap"]
    assert [i["crop"] for i in overlaps] == ["overlap"]
    assert overlaps[0]["severity"] == "high"
    assert set(overlaps[0]["classes"]) == {"unit_label", "promo_price"}
    assert overlaps[0]["detail"]["overlap_of_unit"] > 0.05


def test_audit_flags_badge_inside_product_image(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "inside.txt": [
                _box(1, 0.10, 0.10, 0.60, 0.70),  # product_image
                _box(7, 0.20, 0.20, 0.40, 0.30),  # bundle_badge fully inside image
            ],
            "outside.txt": [
                _box(1, 0.10, 0.10, 0.40, 0.40),
                _box(6, 0.55, 0.55, 0.85, 0.65),
            ],
        },
    )
    report = audit.audit_labels(labels)
    inside = [i for i in report["issues"] if i["rule"] == "badge_in_product_image"]
    assert [i["crop"] for i in inside] == ["inside"]
    assert inside[0]["severity"] == "medium"
    assert inside[0]["classes"] == ["product_image", "bundle_badge"]
    assert inside[0]["detail"]["containment"] == 1.0


def test_audit_flags_non_badge_labels_inside_product_image(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "nested_name.txt": [
                _box(1, 0.10, 0.10, 0.80, 0.80),
                _box(0, 0.20, 0.50, 0.60, 0.60),
            ],
            "nested_price.txt": [
                _box(1, 0.10, 0.10, 0.80, 0.80),
                _box(3, 0.20, 0.20, 0.60, 0.35),
            ],
            "clean.txt": [
                _box(1, 0.10, 0.10, 0.50, 0.50),
                _box(2, 0.60, 0.60, 0.90, 0.70),
            ],
        },
    )
    report = audit.audit_labels(labels)
    nested = [i for i in report["issues"] if i["rule"] == "label_in_product_image"]
    assert [(i["crop"], i["classes"][1]) for i in nested] == [
        ("nested_name", "product_name"),
        ("nested_price", "promo_price"),
    ]
    assert all(i["severity"] == "medium" for i in nested)


def test_audit_allows_documented_external_badge_exception(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "diag.txt": [
                _box(1, 0.05, 0.10, 0.80, 0.85),
                _box(6, 0.45, 0.25, 0.75, 0.45),
            ]
        },
    )
    report = audit.audit_labels(
        labels, allowed_image_overlaps={("diag", "promo_badge")}
    )
    rules = {i["rule"] for i in report["issues"]}
    assert "badge_in_product_image" not in rules
    assert "label_in_product_image" not in rules


def test_audit_flags_price_too_tall_relative_to_class_median(tmp_path):
    rows = [
        _box(2, 0.10, 0.10, 0.30, 0.16),  # h=0.06
        _box(2, 0.10, 0.20, 0.30, 0.26),  # h=0.06
        _box(2, 0.10, 0.30, 0.30, 0.36),  # h=0.06
        _box(2, 0.10, 0.50, 0.60, 0.70),  # h=0.20 (>2x median 0.06)
        _box(3, 0.10, 0.75, 0.70, 0.95),  # promo_price h=0.20, solo -> not tall
    ]
    labels = _write_labels(tmp_path, {"tall.txt": rows})
    report = audit.audit_labels(labels)
    tall = [i for i in report["issues"] if i["rule"] == "price_too_tall"]
    assert len(tall) == 1
    assert tall[0]["severity"] == "medium"
    assert tall[0]["classes"] == ["normal_price"]
    assert tall[0]["detail"]["ratio"] > 2.0


def test_audit_flags_unit_label_large_and_name_overlap(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "large.txt": [
                _box(4, 0.05, 0.80, 0.90, 0.88),  # width 0.85 -> oversized
            ],
            "nested.txt": [
                _box(0, 0.05, 0.10, 0.60, 0.30),  # product_name
                _box(4, 0.08, 0.24, 0.50, 0.29),  # unit_label mostly inside name
            ],
            "clean.txt": [
                _box(0, 0.05, 0.10, 0.40, 0.20),
                _box(4, 0.05, 0.25, 0.40, 0.32),
            ],
        },
    )
    report = audit.audit_labels(labels)
    large = [i for i in report["issues"] if i["rule"] == "unit_label_oversized"]
    nested = [i for i in report["issues"] if i["rule"] == "unit_label_overlap_name"]
    assert [i["crop"] for i in large] == ["large"]
    assert [i["crop"] for i in nested] == ["nested"]
    assert all(i["severity"] == "medium" for i in large + nested)


def test_audit_review_rules_empty_missing_image_and_manifest(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "empty.txt": [],
            "no_image.txt": [
                _box(0, 0.10, 0.10, 0.60, 0.20),
                _box(3, 0.10, 0.30, 0.50, 0.45),
            ],
            "extra.txt": [_box(0, 0.10, 0.10, 0.60, 0.20)],
        },
    )
    report = audit.audit_labels(
        labels, manifest=["empty", "no_image", "absent"]
    )
    rules = {(i["rule"], i["crop"]) for i in report["issues"]}
    assert ("crop_no_labels", "empty") in rules
    assert ("missing_product_image", "no_image") in rules
    assert ("label_not_in_manifest", "extra") in rules
    assert ("missing_label_file", "absent") in rules
    assert all(i["severity"] == "review" for i in report["issues"])


def test_audit_cli_writes_report_and_overlays(tmp_path):
    labels = _write_labels(
        tmp_path,
        {
            "crop_a.txt": [
                _box(4, 0.10, 0.60, 0.80, 0.75),
                _box(3, 0.10, 0.70, 0.80, 0.85),
            ]
        },
    )
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (120, 100), "white").save(images / "crop_a.png")
    out = tmp_path / "audit_out"

    code = audit.main(
        ["--labels-dir", str(labels), "--images-dir", str(images), "--out", str(out)]
    )

    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["labels_total"] == 1
    assert report["summary"]["issue_counts"]["unit_label_price_overlap"] == 1
    md = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "unit_label_price_overlap" in md
    assert (out / "overlays" / "crop_a.png").exists()
