"""OpenCV multi-class bbox annotator for hierarchical layout OCR (YOLO labels).

Hotkeys: 1..8 pilih class, drag kiri untuk menggambar box, klik kanan pada box
untuk menghapus box itu, Enter/N simpan lalu lanjut, U undo box terakhir,
C hapus semua box, Q simpan lalu keluar.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from . import schema

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PALETTE = [
    (40, 220, 40),
    (0, 200, 255),
    (255, 120, 40),
    (230, 60, 200),
    (60, 60, 255),
    (255, 255, 40),
    (0, 140, 255),
    (180, 180, 180),
]


def read_boxes(
    label_path: Path, classes: Sequence[str], width: int, height: int
) -> list[tuple[int, int, int, int, int]]:
    """Read a YOLO label file into (class_id, x1, y1, x2, y2) pixel boxes."""
    boxes: list[tuple[int, int, int, int, int]] = []
    for class_id, cx, cy, bw, bh in schema.load_yolo_labels(Path(label_path), len(classes)):
        _, x1, y1, x2, y2 = schema.yolo_to_box(class_id, cx, cy, bw, bh, width, height)
        boxes.append((class_id, x1, y1, x2, y2))
    return boxes


def write_boxes(
    label_path: Path,
    boxes: Sequence[tuple[int, int, int, int, int]],
    width: int,
    height: int,
    classes: Sequence[str],
) -> Path:
    """Write (class_id, x1, y1, x2, y2) pixel boxes to a YOLO label file."""
    rows = []
    for class_id, x1, y1, x2, y2 in boxes:
        if not 0 <= int(class_id) < len(classes):
            raise ValueError(f"class_id tidak dikenal: {class_id}")
        rows.append(schema.box_to_yolo((x1, y1, x2, y2), width, height, class_id))
    return schema.save_yolo_labels(label_path, rows)


def resolve_boxes(
    label_path: Path,
    prelabel_path: Path | None,
    classes: Sequence[str],
    width: int,
    height: int,
) -> list[tuple[int, int, int, int, int]]:
    """Prefer saved review labels, then fall back to draft prelabels, then empty."""
    label_path = Path(label_path)
    if label_path.exists() and label_path.read_text(encoding="utf-8").strip():
        return read_boxes(label_path, classes, width, height)
    if prelabel_path is not None:
        prelabel_path = Path(prelabel_path)
        if prelabel_path.exists() and prelabel_path.read_text(encoding="utf-8").strip():
            return read_boxes(prelabel_path, classes, width, height)
    return []


def run_annotator(
    images_dir: Path,
    labels_dir: Path,
    stage: str,
    only_missing: bool = False,
    prelabels_dir: Path | None = None,
) -> int:
    import cv2

    classes = schema.stage_classes(stage)
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if only_missing:
        paths = [
            path for path in paths
            if not (labels_dir / f"{path.stem}.txt").exists()
            or not (labels_dir / f"{path.stem}.txt").read_text(encoding="utf-8").strip()
        ]
    if not paths:
        print(f"Tidak ada gambar untuk dianotasi di {images_dir}")
        return 1

    window = f"Layout OCR annotator - {stage}"
    state: dict = {
        "drag_start": None,
        "drag_end": None,
        "boxes": [],
        "image": None,
        "scale": 1.0,
        "class_id": 0,
    }

    def mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag_start"] = (x, y)
            state["drag_end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drag_start"] is not None:
            state["drag_end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drag_start"] is not None:
            x0, y0 = state["drag_start"]
            x1, y1 = x, y
            scale = state["scale"]
            height, width = state["image"].shape[:2]
            left, right = sorted((max(0, round(x0 / scale)), min(width, round(x1 / scale))))
            top, bottom = sorted((max(0, round(y0 / scale)), min(height, round(y1 / scale))))
            if right - left >= 12 and bottom - top >= 12:
                state["boxes"].append((state["class_id"], left, top, right, bottom))
            state["drag_start"] = None
            state["drag_end"] = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            scale = state["scale"]
            point_x, point_y = x / scale, y / scale
            for index in range(len(state["boxes"]) - 1, -1, -1):
                _class_id, left, top, right, bottom = state["boxes"][index]
                if left <= point_x <= right and top <= point_y <= bottom:
                    state["boxes"].pop(index)
                    break

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, mouse)
    index = 0
    while index < len(paths):
        path = paths[index]
        image = cv2.imread(str(path))
        if image is None:
            print(f"Lewati gambar tidak terbaca: {path.name}")
            index += 1
            continue
        height, width = image.shape[:2]
        scale = min(1180 / width, 760 / height, 1.0)
        shown = cv2.resize(image, (round(width * scale), round(height * scale)))
        label_path = labels_dir / f"{path.stem}.txt"
        prelabel_path = (
            Path(prelabels_dir) / f"{path.stem}.txt" if prelabels_dir is not None else None
        )
        state.update({
            "image": image,
            "scale": scale,
            "boxes": resolve_boxes(label_path, prelabel_path, classes, width, height),
            "class_id": 0,
        })
        print(
            f"{index + 1}/{len(paths)}: {path.name} | classes: "
            + ", ".join(f"{i + 1}={name}" for i, name in enumerate(classes))
        )
        while True:
            canvas = shown.copy()
            for class_id, left, top, right, bottom in state["boxes"]:
                color = PALETTE[class_id % len(PALETTE)]
                cv2.rectangle(
                    canvas,
                    (round(left * scale), round(top * scale)),
                    (round(right * scale), round(bottom * scale)),
                    color,
                    2,
                )
                cv2.putText(
                    canvas,
                    classes[class_id],
                    (round(left * scale) + 3, max(12, round(top * scale) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            if state["drag_start"] and state["drag_end"]:
                cv2.rectangle(
                    canvas,
                    state["drag_start"],
                    state["drag_end"],
                    PALETTE[state["class_id"] % len(PALETTE)],
                    2,
                )
            current = state["class_id"]
            status = (
                f"class {current + 1}={classes[current]} | 1-{len(classes)} pilih class | "
                "Enter/N save next | Klik kanan hapus box | U undo | C clear | Q save+quit"
            )
            cv2.putText(
                canvas, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2, cv2.LINE_AA
            )
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (10, 13, ord("n"), ord("N")):
                write_boxes(label_path, state["boxes"], width, height, classes)
                print(f"Saved {len(state['boxes'])} box(es): {label_path.name}")
                index += 1
                break
            if key in (ord("u"), ord("U")) and state["boxes"]:
                state["boxes"].pop()
            elif key in (ord("c"), ord("C")):
                state["boxes"].clear()
            elif key in (ord("q"), ord("Q")):
                write_boxes(label_path, state["boxes"], width, height, classes)
                print(f"Saved {len(state['boxes'])} box(es): {label_path.name}")
                cv2.destroyAllWindows()
                return 0
            elif ord("1") <= key <= ord("9"):
                candidate = key - ord("1")
                if candidate < len(classes):
                    state["class_id"] = candidate
    cv2.destroyAllWindows()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage2")
    parser.add_argument("--only-missing", action="store_true")
    parser.add_argument(
        "--prelabels",
        type=Path,
        default=None,
        help="Folder label draft (prelabel otomatis); dipakai jika label target belum ada",
    )
    args = parser.parse_args(argv)
    return run_annotator(
        args.images,
        args.labels,
        args.stage,
        only_missing=args.only_missing,
        prelabels_dir=args.prelabels,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
