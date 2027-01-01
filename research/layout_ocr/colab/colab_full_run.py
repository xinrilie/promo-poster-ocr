"""One-shot Google Colab runner: grouped split, Stage-2 train, eval, OCR benchmark.

Everything heavy runs in Colab; the laptop only edits code and runs pytest.

Typical use from a Colab cell:

    !git clone https://github.com/xinrilie/promo-poster-ocr.git
    %cd promo-poster-ocr
    !python research/layout_ocr/colab/colab_full_run.py

Artifacts are written to /content/drive/MyDrive/promo_poster_ocr_colab:
reports, grouped Stage-2 weights, grouped-val metrics for the released baseline
and the retrained model, and the OCR text benchmark result.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELEASE = "v0.4.2"
DEFAULT_REPO = "xinrilie/promo-poster-ocr"
DEFAULT_OUT_DIR = "/content/drive/MyDrive/promo_poster_ocr_colab"
DEFAULT_WORK_DIR = "/content/promo_poster_ocr_work"
PACKAGES = (
    ("ultralytics", "ultralytics==8.4.215"),
    ("rapidocr", "rapidocr==3.10.0"),
    ("onnxruntime", "onnxruntime==1.31.0"),
)


def release_asset_url(repo: str, release: str, asset_name: str) -> str:
    return f"https://github.com/{repo}/releases/download/{release}/{asset_name}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_asset(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    path = Path(path)
    actual_bytes = path.stat().st_size
    if actual_bytes != int(expected_bytes):
        raise ValueError(f"Ukuran {path.name} beda: {actual_bytes} != {expected_bytes}")
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha256:
        raise ValueError(f"SHA-256 {path.name} beda: {actual_sha} != {expected_sha256}")


def download_file(url: str, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    request = urllib.request.Request(url, headers={"User-Agent": "promo-poster-ocr-colab"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    tmp.replace(dest)
    return dest


def fetch_release_assets(repo: str, release: str, download_dir: Path, kinds: Sequence[str]) -> tuple[dict, dict[str, Path]]:
    download_dir = Path(download_dir)
    manifest_name = f"promo_poster_ocr_{release}_manifest.json"
    manifest_path = download_file(release_asset_url(repo, release, manifest_name), download_dir / manifest_name)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest.get("assets") or {}
    paths: dict[str, Path] = {}
    for kind in kinds:
        name = f"promo_poster_ocr_{release}_{kind}.zip"
        if name not in assets:
            raise KeyError(f"Asset {name} tidak ada di manifest {release}")
        path = download_file(release_asset_url(repo, release, name), download_dir / name)
        verify_asset(path, assets[name]["bytes"], assets[name]["sha256"])
        paths[kind] = path
    return manifest, paths


def resolve_assets(
    repo: str,
    release: str,
    download_dir: Path,
    kinds: Sequence[str],
    *,
    dataset_zip: Path | None = None,
    weights_zip: Path | None = None,
) -> tuple[dict, dict[str, Path]]:
    overrides = {"dataset": dataset_zip, "weights": weights_zip}
    paths: dict[str, Path] = {}
    missing: list[str] = []
    for kind in kinds:
        override = overrides.get(kind)
        if override is None:
            missing.append(kind)
            continue
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(f"override lokal {kind} tidak ditemukan: {path}")
        paths[kind] = path
    manifest: dict = {}
    if missing:
        manifest, fetched = fetch_release_assets(repo, release, download_dir, missing)
        paths.update(fetched)
    return manifest, paths


def extract_zip(zip_path: Path, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(out_dir)
    return out_dir


def find_stage_root(extract_dir: Path, stage: str) -> Path:
    matches = sorted(Path(extract_dir).glob(f"*/{stage}/data.yaml"))
    if not matches:
        matches = sorted(Path(extract_dir).glob(f"**/{stage}/data.yaml"))
    if not matches:
        raise FileNotFoundError(f"{stage}/data.yaml tidak ditemukan di {extract_dir}")
    return matches[0].parent


def find_weight(extract_dir: Path, filename: str) -> Path:
    matches = sorted(Path(extract_dir).glob(f"**/{filename}"))
    if not matches:
        raise FileNotFoundError(f"{filename} tidak ditemukan di {extract_dir}")
    return matches[0]


def ensure_colab_drive(out_dir: Path) -> None:
    if not Path("/content").exists():
        return
    if importlib.util.find_spec("google.colab") is None:
        return
    if not Path("/content/drive/MyDrive").exists():
        from google.colab import drive

        drive.mount("/content/drive")
    if str(out_dir).startswith("/content/drive/") and not Path("/content/drive/MyDrive").exists():
        raise RuntimeError("Google Drive belum ter-mount; jalankan drive.mount('/content/drive') dulu")


def ensure_packages(packages: Sequence[tuple[str, str]] | None = None) -> None:
    missing = []
    for module_name, spec in packages or PACKAGES:
        if importlib.util.find_spec(module_name) is None:
            missing.append(spec)
    if not missing:
        return
    print(f"[pip] install: {' '.join(missing)}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def torch_device() -> str:
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def per_class_metrics(box, names: dict[int, str]) -> tuple[dict, dict]:
    """Return (per_class_map50_95, per_class_map50) keyed by class name.

    Ultralytics aligns ap/ap50 rows with ap_class_index (only classes present in
    labels) and fills box.maps for absent classes with the overall mAP. Map by
    ap_class_index and report None for classes that have no val instances.
    """
    class_indices = getattr(box, "ap_class_index", None)
    if class_indices is None:
        present = list(range(len(names)))
    else:
        present = [int(index) for index in class_indices]

    def collect(attr):
        raw = getattr(box, attr, None)
        if raw is None:
            return {int(index): None for index in names}
        try:
            seq = [float(value) for value in raw]
        except (TypeError, ValueError):
            return {int(index): None for index in names}
        mapping = {int(index): None for index in names}
        for pos, class_index in enumerate(present):
            if pos >= len(seq):
                break
            value = seq[pos]
            mapping[class_index] = value if math.isfinite(value) else None
        return mapping

    map50_95_by_class = collect("ap")
    map50_by_class = collect("ap50")
    ordered = sorted(names.items())
    return (
        {str(name): {"map50_95": map50_95_by_class.get(int(index))} for index, name in ordered},
        {str(name): {"map50_95": map50_by_class.get(int(index))} for index, name in ordered},
    )


def evaluate_stage2(weights: Path, data_yaml: Path, *, imgsz: int, device: str, project: Path, name: str) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        imgsz=int(imgsz),
        split="val",
        device=device,
        project=str(project),
        name=name,
        plots=False,
        verbose=False,
    )
    names = metrics.names
    if not isinstance(names, dict):
        names = {index: value for index, value in enumerate(names)}
    box = metrics.box
    per_class_map50_95, per_class_map50 = per_class_metrics(box, names)
    result = {
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "imgsz": int(imgsz),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_map50_95": per_class_map50_95,
        "per_class_map50": per_class_map50,
    }
    return result


def run_ocr_benchmark(gt_path: Path, images_dir: Path, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "ocr_pred_v1.json"
    score_path = out_dir / "ocr_score_v1.json"
    for command in (
        ["predict", "--gt", str(gt_path), "--images-dir", str(images_dir), "--out", str(pred_path)],
        ["score", "--gt", str(gt_path), "--pred", str(pred_path), "--out", str(score_path)],
    ):
        subprocess.check_call(
            [sys.executable, "-X", "utf8", "-m", "research.layout_ocr.ocr_bench", *command],
            cwd=str(REPO_ROOT),
        )
    return json.loads(score_path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", default=DEFAULT_RELEASE)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--work-dir", type=Path, default=Path(DEFAULT_WORK_DIR))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--name", default="stage2_grouped")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--dataset-zip", type=Path, default=None, help="Pakai zip dataset lokal/Drive, bukan release GitHub")
    parser.add_argument("--weights-zip", type=Path, default=None, help="Pakai zip weights lokal/Drive, bukan release GitHub")
    parser.add_argument("--val-posters", default=None, help="Daftar poster val eksplisit, pisahkan dengan koma")
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    work_dir = args.work_dir
    ensure_colab_drive(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    ensure_packages()

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from research.layout_ocr import group_eval, train_yolo

    print(f"[release] {args.repo} {args.release}")
    manifest, asset_paths = resolve_assets(
        args.repo,
        args.release,
        work_dir / "release",
        ("dataset", "weights"),
        dataset_zip=args.dataset_zip,
        weights_zip=args.weights_zip,
    )
    print(f"[assets] dataset={asset_paths['dataset']} weights={asset_paths['weights']}")
    dataset_dir = extract_zip(asset_paths["dataset"], work_dir / "dataset")
    weights_dir = extract_zip(asset_paths["weights"], work_dir / "weights")
    stage2_root = find_stage_root(dataset_dir, "stage2")
    baseline_weights = find_weight(weights_dir, "stage2_best.pt")

    reports_dir = out_dir / "reports"
    metrics_dir = out_dir / "metrics"
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    original_leak = group_eval.dataset_leakage(stage2_root)
    (reports_dir / "leakage_original.json").write_text(
        json.dumps(original_leak, indent=2), encoding="utf-8"
    )
    grouped_root = work_dir / "stage2_grouped"
    val_posters = [part.strip() for part in (args.val_posters or "").split(",") if part.strip()] or None
    split_report = group_eval.split_by_poster(
        stage2_root,
        grouped_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
        stage="stage2",
        force=True,
        val_posters=val_posters,
    )
    (reports_dir / "grouped_split.json").write_text(
        json.dumps(split_report, indent=2), encoding="utf-8"
    )
    grouped_leak = group_eval.dataset_leakage(grouped_root)
    (reports_dir / "leakage_grouped.json").write_text(
        json.dumps(grouped_leak, indent=2), encoding="utf-8"
    )
    print(
        f"[split] grouped train={split_report.get('train_items')} val={split_report.get('val_items')} "
        f"leak={grouped_leak.get('leak_fraction')}"
    )

    device = torch_device()
    if device == "cpu":
        print("[warn] GPU tidak tersedia; training akan jalan di CPU dan lambat.")

    baseline_metrics = evaluate_stage2(
        baseline_weights,
        grouped_root / "data.yaml",
        imgsz=args.imgsz,
        device=device,
        project=out_dir / "runs" / "val",
        name="baseline_release_stage2",
    )
    (metrics_dir / "baseline_release_stage2_grouped_val.json").write_text(
        json.dumps(baseline_metrics, indent=2), encoding="utf-8"
    )
    print(f"[baseline] mAP50={baseline_metrics['map50']:.4f} mAP50-95={baseline_metrics['map50_95']:.4f}")

    result = train_yolo.train_stage(
        "stage2",
        grouped_root / "data.yaml",
        base_model="yolo11n.pt",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=out_dir / "runs",
        name=args.name,
        seed=args.seed,
        workers=2,
        patience=25,
    )
    save_dir = Path(getattr(result, "save_dir", out_dir / "runs" / args.name))
    best_weight = save_dir / "weights" / "best.pt"
    if not best_weight.exists():
        raise FileNotFoundError(f"best.pt tidak ditemukan: {best_weight}")
    saved_weight = out_dir / "weights" / "stage2_grouped_best.pt"
    saved_weight.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weight, saved_weight)
    if args.export_onnx:
        train_yolo.export_onnx(saved_weight, imgsz=args.imgsz)

    trained_metrics = evaluate_stage2(
        saved_weight,
        grouped_root / "data.yaml",
        imgsz=args.imgsz,
        device=device,
        project=out_dir / "runs" / "val",
        name="trained_stage2_grouped",
    )
    (metrics_dir / "trained_stage2_grouped_val.json").write_text(
        json.dumps(trained_metrics, indent=2), encoding="utf-8"
    )
    print(f"[trained] mAP50={trained_metrics['map50']:.4f} mAP50-95={trained_metrics['map50_95']:.4f}")

    ocr_score = None
    if not args.skip_ocr:
        ocr_score = run_ocr_benchmark(
            REPO_ROOT / "research" / "layout_ocr" / "benchmarks" / "ocr_text_v1.json",
            stage2_root / "images" / "val",
            out_dir / "ocr",
        )
        print(
            f"[ocr] {ocr_score['overall']['matched']}/{ocr_score['overall']['count']} "
            f"({ocr_score['overall']['accuracy']:.3f})"
        )

    summary = {
        "release": args.release,
        "repo": args.repo,
        "release_assets": manifest.get("assets", {}),
        "input_assets": {kind: str(path) for kind, path in asset_paths.items()},
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "grouped_split": split_report,
        "grouped_leakage": grouped_leak,
        "baseline_metrics": baseline_metrics,
        "trained_metrics": trained_metrics,
        "ocr_overall": (ocr_score or {}).get("overall"),
        "saved_weight": str(saved_weight),
        "device": device,
    }
    (out_dir / "colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] artifacts: {out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
