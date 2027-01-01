"""Build versioned release archives (source, dataset, weights) for GitHub Releases."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from . import schema

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_version(version: str) -> str:
    return version[1:] if version.startswith(("v", "V")) else version


def _portable_data_yaml(stage: str) -> str:
    classes = schema.stage_classes(stage)
    lines = ["path: .", "train: images/train", "val: images/val", f"nc: {len(classes)}", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(classes)]
    return "\n".join(lines) + "\n"


def build_dataset_zip(
    out_dir: Path,
    version: str,
    data_root: Path = REPO_ROOT / "research/layout_ocr/data",
    *,
    stage2_root: Path | None = None,
) -> Path:
    version = _clean_version(version)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"promo_poster_ocr_v{version}_dataset.zip"
    prefix = f"promo_poster_ocr_dataset_v{version}"
    counts = {}
    stage_roots = {
        "stage1": Path(data_root) / "stage1",
        "stage2": Path(stage2_root) if stage2_root is not None else Path(data_root) / "stage2",
    }
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for stage, root in stage_roots.items():
            if not root.exists():
                continue
            stage_counts = Counter()
            for split in ("train", "val"):
                for kind in ("images", "labels"):
                    folder = root / kind / split
                    if not folder.exists():
                        continue
                    for file in sorted(folder.iterdir()):
                        if file.is_file():
                            zf.write(file, f"{prefix}/{stage}/{kind}/{split}/{file.name}")
                            if kind == "labels" and file.suffix == ".txt":
                                for line in file.read_text(encoding="utf-8").splitlines():
                                    parts = line.split()
                                    if len(parts) == 5:
                                        stage_counts[int(float(parts[0]))] += 1
            zf.writestr(f"{prefix}/{stage}/data.yaml", _portable_data_yaml(stage))
            counts[stage] = {
                schema.stage_classes(stage)[k]: v for k, v in sorted(stage_counts.items())
            }
        manifest = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "kind": "dataset",
            "classes": {"stage1": list(schema.STAGE1_CLASSES), "stage2": list(schema.STAGE2_CLASSES)},
            "box_counts": counts,
            "total_boxes": sum(sum(v.values()) for v in counts.values()),
        }
        zf.writestr(f"{prefix}/metadata.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    return target


def build_weights_zip(out_dir: Path, version: str, weights_dir: Path) -> Path | None:
    version = _clean_version(version)
    weights = [p for p in sorted(Path(weights_dir).glob("*.pt")) if p.is_file()]
    if not weights:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"promo_poster_ocr_v{version}_weights.zip"
    prefix = f"promo_poster_ocr_weights_v{version}"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for weight in weights:
            zf.write(weight, f"{prefix}/{weight.name}")
        manifest = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "kind": "weights",
            "files": {w.name: w.stat().st_size for w in weights},
        }
        zf.writestr(f"{prefix}/metadata.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    return target


def build_source_zip(out_dir: Path, version: str, repo_root: Path = REPO_ROOT) -> Path:
    version = _clean_version(version)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"promo_poster_ocr_v{version}_source.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", f"--prefix=promo-poster-ocr-v{version}/", "-o", str(target), "HEAD"],
        cwd=repo_root,
        check=True,
    )
    return target


def build_release(version: str, out_dir: Path = REPO_ROOT / "research/layout_ocr/releases",
                  data_root: Path = REPO_ROOT / "research/layout_ocr/data",
                  weights_dir: Path = REPO_ROOT / "research/layout_ocr/weights",
                  *, stage2_root: Path | None = None) -> dict:
    version = _clean_version(version)
    out_dir = Path(out_dir)
    assets = [
        build_source_zip(out_dir, version),
        build_dataset_zip(out_dir, version, data_root, stage2_root=stage2_root),
    ]
    weights = build_weights_zip(out_dir, version, weights_dir)
    if weights is not None:
        assets.append(weights)
    manifest = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "assets": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)} for p in assets},
    }
    manifest_path = out_dir / f"promo_poster_ocr_v{version}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"assets": assets, "manifest": manifest_path}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release version, e.g. v0.2.0")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "research/layout_ocr/releases")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "research/layout_ocr/data")
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "research/layout_ocr/weights")
    parser.add_argument("--stage2-root", type=Path, default=None, help="Folder stage2 terpisah (mis. stage2_grouped)")
    args = parser.parse_args(argv)
    result = build_release(args.version, args.out, args.data_root, args.weights_dir, stage2_root=args.stage2_root)
    for asset in result["assets"]:
        print(f"ASSET {asset.name} {asset.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"MANIFEST {result['manifest']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
