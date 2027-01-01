"""Eval-only Google Colab runner: Stage-2 crop metrics + end-to-end poster eval.

No training. Compares released/overriding weight bundles on an already grouped
dataset zip (stage1 poster images/labels + stage2 crop images/labels).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_REPO = "xinrilie/promo-poster-ocr"
DEFAULT_RELEASES = "v0.4.1,v0.4.2"
DEFAULT_OUT_DIR = "/content/drive/MyDrive/promo_poster_ocr_colab/val_gap_v0_4_3"
DEFAULT_WORK_DIR = "/content/promo_poster_ocr_work_val_gap"
OCR_BENCHMARK_GT = REPO_ROOT / "research" / "layout_ocr" / "benchmarks" / "ocr_text_v1.json"


def _colab_full_run():
    from research.layout_ocr.colab import colab_full_run

    return colab_full_run


def resolve_weight_targets(
    releases: Sequence[str],
    overrides: Sequence[str],
    *,
    repo: str,
    download_dir: Path,
    fetch_assets: Callable[[str, str, Path, Sequence[str]], tuple[dict, dict[str, Path]]] | None = None,
    resolve_local: Callable[[str], Path] | None = None,
) -> dict[str, Path]:
    """Resolve release weight zips and NAME=PATH local overrides in order."""
    if fetch_assets is None:
        fetch_assets = _colab_full_run().fetch_release_assets
    if resolve_local is None:
        resolve_local = lambda raw: Path(raw).expanduser().resolve()
    targets: dict[str, Path] = {}
    for raw_release in releases or []:
        release = str(raw_release).strip()
        if not release:
            continue
        if release in targets:
            raise ValueError(f"Target weights duplikat: {release}")
        _manifest, paths = fetch_assets(repo, release, Path(download_dir), ("weights",))
        if "weights" not in paths:
            raise KeyError(f"Asset weights tidak dikembalikan untuk {release}")
        targets[release] = Path(paths["weights"])
    for raw_override in overrides or []:
        text = str(raw_override)
        if "=" not in text:
            raise ValueError(f"Override weights harus berformat NAME=PATH: {text!r}")
        name, _, raw_path = text.partition("=")
        name = name.strip()
        raw_path = raw_path.strip()
        if not name or not raw_path:
            raise ValueError(f"Override weights harus berformat NAME=PATH: {text!r}")
        if name in targets:
            raise ValueError(f"Target weights duplikat: {name}")
        path = Path(resolve_local(raw_path))
        if not path.is_file():
            raise FileNotFoundError(f"File weights override {name} tidak ditemukan: {path}")
        targets[name] = path
    return targets


def find_weight_pair(root: Path) -> tuple[Path, Path]:
    """Locate stage1_best.pt and stage2_best.pt inside an extracted weights dir."""
    root = Path(root)
    stage1 = sorted(root.glob("**/stage1_best.pt"))
    if not stage1:
        raise FileNotFoundError(f"stage1_best.pt tidak ditemukan di {root}")
    stage2 = sorted(root.glob("**/stage2_best.pt"))
    if not stage2:
        raise FileNotFoundError(f"stage2_best.pt tidak ditemukan di {root}")
    return stage1[0], stage2[0]


def _condense_e2e(e2e_result: dict[str, Any] | None) -> dict[str, Any]:
    condensed: dict[str, Any] = {}
    for key in ("stage1", "stage2"):
        stage = (e2e_result or {}).get(key)
        if isinstance(stage, dict):
            condensed[key] = {
                field: stage[field]
                for field in ("overall", "by_class", "text")
                if field in stage
            }
            if key == "stage2" and "text" not in condensed[key]:
                condensed[key]["text"] = {}
    return condensed


def build_summary(
    *,
    dataset_zip: Path,
    weight_targets: dict[str, Path],
    split_report: dict[str, Any],
    grouped_leak: dict[str, Any],
    results: dict[str, dict[str, Any]],
    ocr_overall: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the compact JSON summary comparing every weight target."""
    summary_results: dict[str, Any] = {}
    for name, raw in results.items():
        raw = raw or {}
        entry: dict[str, Any] = {"stage2_crop": raw.get("stage2_crop")}
        entry.update(_condense_e2e(raw.get("e2e")))
        for extra in ("e2e_metrics_path", "predictions_path", "error"):
            if raw.get(extra) is not None:
                entry[extra] = raw[extra]
        summary_results[name] = entry
    return {
        "dataset_zip": str(dataset_zip),
        "weight_targets": {name: str(path) for name, path in weight_targets.items()},
        "grouped_split": split_report,
        "grouped_leakage": grouped_leak,
        "results": summary_results,
        "ocr_overall": ocr_overall,
    }


def _class_counts(label_paths: Sequence[Path], classes: Sequence[str]) -> dict[str, int]:
    counts = {name: 0 for name in classes}
    for path in label_paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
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


def build_split_report(stage2_root: Path) -> dict[str, Any]:
    from research.layout_ocr import group_eval, schema

    stage2_root = Path(stage2_root)
    train_labels = sorted((stage2_root / "labels" / "train").glob("*.txt"))
    val_labels = sorted((stage2_root / "labels" / "val").glob("*.txt"))
    if not val_labels:
        raise FileNotFoundError(f"Label val Stage-2 kosong: {stage2_root / 'labels' / 'val'}")
    val_posters = sorted({group_eval.poster_id(path.name) for path in val_labels})
    train_posters = sorted({group_eval.poster_id(path.name) for path in train_labels})
    return {
        "stage": "stage2",
        "total_items": len(train_labels) + len(val_labels),
        "train_items": len(train_labels),
        "val_items": len(val_labels),
        "train_posters": train_posters,
        "val_posters": val_posters,
        "class_counts": {
            "train": _class_counts(train_labels, schema.STAGE2_CLASSES),
            "val": _class_counts(val_labels, schema.STAGE2_CLASSES),
        },
    }


def prepare_ocr_benchmark_images(stage2_root: Path, gt_path: Path, dest: Path) -> Path:
    """Collect only the benchmark crop images from train/val into one folder."""
    stage2_root = Path(stage2_root)
    gt_path = Path(gt_path)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    elements = payload.get("elements") if isinstance(payload, dict) else payload
    crops = sorted({str(item.get("crop")) for item in (elements or []) if item.get("crop")})
    missing: list[str] = []
    for crop in crops:
        found: Path | None = None
        for split in ("val", "train"):
            folder = stage2_root / "images" / split
            for suffix in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                candidate = folder / f"{crop}{suffix}"
                if candidate.is_file():
                    found = candidate
                    break
            if found is not None:
                break
        if found is None:
            missing.append(crop)
            continue
        target = dest / found.name
        if not target.exists():
            shutil.copy2(found, target)
    if missing:
        raise FileNotFoundError(f"Gambar crop benchmark tidak ditemukan: {missing}")
    return dest


def prepare_stage2_data_yaml(stage2_root: Path, out_path: Path) -> Path:
    """Write an Ultralytics data.yaml with an absolute dataset root."""
    from research.layout_ocr import schema

    return schema.write_data_yaml(Path(out_path), Path(stage2_root), schema.STAGE2_CLASSES)


def _safe_name(name: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in name)


def run_e2e_predictions(
    stage1_weights: Path,
    stage2_weights: Path,
    stage1_root: Path,
    *,
    device: str,
    stage1_imgsz: int,
    stage2_imgsz: int,
    conf: float,
) -> dict[str, Any]:
    from research.layout_ocr import pipeline, run_pipeline

    stage1_detect = pipeline.UltralyticsDetector(
        stage1_weights, "stage1", imgsz=stage1_imgsz, conf=conf, device=device
    )
    stage2_detect = pipeline.UltralyticsDetector(
        stage2_weights, "stage2", imgsz=stage2_imgsz, conf=conf, device=device
    )
    ocr = pipeline.RapidOCRText()
    image_dir = Path(stage1_root) / "images" / "val"
    predictions: dict[str, Any] = {}
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        image = run_pipeline.load_bgr(path)
        predictions[path.stem] = pipeline.analyze_poster(
            image,
            stage1_detect,
            stage2_detect,
            ocr,
            min_card_confidence=conf,
            min_element_confidence=conf,
        )
    return predictions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-zip", type=Path, required=True)
    parser.add_argument("--releases", default=DEFAULT_RELEASES)
    parser.add_argument("--weights", action="append", default=[], help="Override NAME=PATH (zip weights), ulang boleh")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--work-dir", type=Path, default=Path(DEFAULT_WORK_DIR))
    parser.add_argument("--stage1-imgsz", type=int, default=1024)
    parser.add_argument("--stage2-imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--text-gt", type=Path, default=None, help="GT teks opsional untuk elemen val")
    parser.add_argument("--ocr-gt", type=Path, default=OCR_BENCHMARK_GT)
    parser.add_argument("--skip-ocr", action="store_true")
    args = parser.parse_args(argv)

    full_run = _colab_full_run()
    from research.layout_ocr import e2e_eval, group_eval

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    full_run.ensure_colab_drive(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = out_dir / "metrics"
    reports_dir = out_dir / "reports"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    full_run.ensure_packages()

    releases = [part.strip() for part in (args.releases or "").split(",") if part.strip()]
    weight_targets = resolve_weight_targets(
        releases,
        args.weights,
        repo=args.repo,
        download_dir=work_dir / "release",
    )
    if not weight_targets:
        raise ValueError("Minimal satu target weights diperlukan")
    print(f"[weights] {', '.join(weight_targets)}")

    dataset_dir = full_run.extract_zip(args.dataset_zip, work_dir / "dataset")
    stage1_root = full_run.find_stage_root(dataset_dir, "stage1")
    stage2_root = full_run.find_stage_root(dataset_dir, "stage2")
    eval_data_yaml = prepare_stage2_data_yaml(stage2_root, work_dir / "stage2_eval_data.yaml")
    print(f"[dataset] stage1={stage1_root} stage2={stage2_root}")

    split_report = build_split_report(stage2_root)
    grouped_leak = group_eval.dataset_leakage(stage2_root)
    (reports_dir / "grouped_split.json").write_text(json.dumps(split_report, indent=2), encoding="utf-8")
    (reports_dir / "leakage_grouped.json").write_text(json.dumps(grouped_leak, indent=2), encoding="utf-8")
    print(
        f"[split] train={split_report['train_items']} val={split_report['val_items']} "
        f"leak={grouped_leak.get('leak_fraction')}"
    )

    poster_gt = e2e_eval.build_poster_ground_truth(
        stage1_root,
        stage2_root,
        split="val",
        text_gt=args.text_gt,
    )
    # Save GT (without absolute image paths if avoidable is unnecessary; compact enough).
    print(
        f"[gt] posters={len(poster_gt['posters'])} "
        f"elements={sum(len(item['elements']) for item in poster_gt['posters'].values())}"
    )

    ocr_overall = None
    ocr_meta: dict[str, Any] = {}
    if not args.skip_ocr:
        ocr_images = prepare_ocr_benchmark_images(stage2_root, args.ocr_gt, work_dir / "ocr_images")
        ocr_score = full_run.run_ocr_benchmark(args.ocr_gt, ocr_images, out_dir / "ocr")
        ocr_overall = ocr_score.get("overall")
        ocr_meta = {
            "gt": str(args.ocr_gt),
            "images_dir": str(ocr_images),
            "overall": ocr_overall,
            "by_class": ocr_score.get("by_class"),
            "note": "Oracle-box OCR benchmark crops may live in grouped train; RapidOCR weights are pretrained.",
        }
        (metrics_dir / "ocr_benchmark.json").write_text(json.dumps(ocr_score, indent=2), encoding="utf-8")
        print(
            f"[ocr] {ocr_overall['matched']}/{ocr_overall['count']} "
            f"accuracy={ocr_overall['accuracy']:.3f}"
        )

    device = full_run.torch_device()
    results: dict[str, dict[str, Any]] = {}
    for name, weights_zip in weight_targets.items():
        safe = _safe_name(name)
        print(f"[target] {name}: {weights_zip}")
        try:
            target_dir = full_run.extract_zip(weights_zip, work_dir / "weights" / safe)
            stage1_weights, stage2_weights = find_weight_pair(target_dir)
            crop_metrics = full_run.evaluate_stage2(
                stage2_weights,
                eval_data_yaml,
                imgsz=args.stage2_imgsz,
                device=device,
                project=out_dir / "runs" / "val",
                name=f"crop_{safe}",
            )
            (metrics_dir / f"stage2_crop_{safe}.json").write_text(
                json.dumps(crop_metrics, indent=2), encoding="utf-8"
            )
            print(
                f"[crop] {name}: mAP50={crop_metrics['map50']:.4f} "
                f"mAP50-95={crop_metrics['map50_95']:.4f}"
            )
            predictions = run_e2e_predictions(
                stage1_weights,
                stage2_weights,
                stage1_root,
                device=device,
                stage1_imgsz=args.stage1_imgsz,
                stage2_imgsz=args.stage2_imgsz,
                conf=args.conf,
            )
            predictions_path = metrics_dir / f"predictions_{safe}.json"
            predictions_path.write_text(
                json.dumps(
                    [
                        {
                            "image": str(poster_gt["posters"][poster]["image"]),
                            "analysis": analysis,
                        }
                        for poster, analysis in sorted(predictions.items())
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            e2e_result = e2e_eval.score_predictions(
                poster_gt, predictions, iou_threshold=args.match_iou
            )
            e2e_path = metrics_dir / f"e2e_{safe}.json"
            e2e_path.write_text(json.dumps(e2e_result, ensure_ascii=False, indent=2), encoding="utf-8")
            results[name] = {
                "stage2_crop": crop_metrics,
                "e2e": e2e_result,
                "e2e_metrics_path": str(e2e_path),
                "predictions_path": str(predictions_path),
            }
            stage2_overall = e2e_result["stage2"]["overall"]
            print(
                f"[e2e] {name}: stage2 F1={stage2_overall['f1']:.4f} "
                f"P={stage2_overall['precision']:.4f} R={stage2_overall['recall']:.4f}"
            )
        except Exception as error:  # keep other targets running, record error
            results[name] = {"error": f"{type(error).__name__}: {error}"}
            print(f"[error] {name}: {error}")

    summary = build_summary(
        dataset_zip=args.dataset_zip,
        weight_targets=weight_targets,
        split_report=split_report,
        grouped_leak=grouped_leak,
        results=results,
        ocr_overall=ocr_overall,
    )
    summary["ocr_benchmark"] = ocr_meta
    summary["args"] = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    summary["device"] = device
    (out_dir / "colab_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] artifacts: {out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
