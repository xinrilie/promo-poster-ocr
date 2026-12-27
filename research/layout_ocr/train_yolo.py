"""Train and export Ultralytics YOLO models for the hierarchical layout stages."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

from . import schema


def default_run_name(base_model: str | Path, stage: str) -> str:
    classes = schema.stage_classes(stage)
    canonical = "stage1" if classes == schema.STAGE1_CLASSES else "stage2"
    return f"{Path(str(base_model)).stem}_{canonical}"


def _default_model_factory(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


def train_stage(
    stage: str,
    data_yaml: str | Path,
    *,
    base_model: str | Path = "yolo11n.pt",
    epochs: int = 100,
    imgsz: int = 1024,
    batch: int = 8,
    device: str | None = None,
    project: str | Path = "runs/layout_ocr",
    name: str | None = None,
    resume: bool = False,
    seed: int = 42,
    workers: int = 2,
    patience: int = 30,
    model_factory: Callable[[str], object] | None = None,
):
    """Train one YOLO stage and return the Ultralytics training result."""
    schema.stage_classes(stage)
    data_path = Path(data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml tidak ditemukan: {data_path}")
    factory = model_factory or _default_model_factory
    model = factory(str(base_model))
    run_name = name or default_run_name(base_model, stage)
    kwargs = {
        "data": str(data_path.resolve()),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "project": str(project),
        "name": run_name,
        "resume": bool(resume),
        "seed": int(seed),
        "workers": int(workers),
        "patience": int(patience),
    }
    if device:
        kwargs["device"] = str(device)
    return model.train(**kwargs)


def export_onnx(
    weights: str | Path,
    *,
    imgsz: int = 1024,
    opset: int = 12,
    model_factory: Callable[[str], object] | None = None,
):
    """Export a trained checkpoint to ONNX for CPU inference."""
    factory = model_factory or _default_model_factory
    model = factory(str(weights))
    return model.export(format="onnx", imgsz=int(imgsz), opset=int(opset))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["stage1", "stage2"])
    parser.add_argument("--data", type=Path, required=True, help="Path ke data.yaml hasil split dataset")
    parser.add_argument("--base-model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Contoh: 0 atau cpu")
    parser.add_argument("--project", type=Path, default=Path("runs/layout_ocr"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args(argv)

    result = train_stage(
        args.stage,
        args.data,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
        seed=args.seed,
        workers=args.workers,
        patience=args.patience,
    )
    print(f"Training selesai: {result}")
    if args.export_onnx:
        save_dir = getattr(result, "save_dir", None)
        if save_dir is None:
            print("save_dir tidak tersedia pada hasil training; export manual dengan export_onnx(best.pt)")
            return 1
        best = Path(save_dir) / "weights" / "best.pt"
        if not best.exists():
            print(f"Best weight tidak ditemukan: {best}")
            return 1
        print(f"ONNX: {export_onnx(best, imgsz=args.imgsz, opset=args.opset)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
