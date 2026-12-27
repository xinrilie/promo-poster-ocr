"""CLI to collect a deduped poster pool, import legacy YOLO labels, and split train/val."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Sequence

from . import dataset, schema


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pool = sub.add_parser("pool", help="Salin gambar unik dari folder sumber ke pool ber-hash")
    pool.add_argument("--source", type=Path, action="append", required=True, help="Folder sumber (bisa diulang)")
    pool.add_argument("--out", type=Path, required=True, help="Folder pool keluaran")
    pool.add_argument(
        "--merchant",
        action="append",
        default=None,
        help="Filter merchant (bisa diulang), mis. --merchant alfamart --merchant alfamidi --merchant indomaret",
    )
    pool.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=MERCHANT",
        help="Override merchant untuk file ber-hash, mis. 0b3b5747e27eaf77=indomaret",
    )

    imp = sub.add_parser("import-labels", help="Impor label YOLO lama dengan mencocokkan hash konten gambar")
    imp.add_argument("--pool-images", type=Path, required=True)
    imp.add_argument("--labels-out", type=Path, required=True)
    imp.add_argument("--source-images", type=Path, required=True)
    imp.add_argument("--source-labels", type=Path, required=True)

    split = sub.add_parser("split", help="Bagi dataset berlabel menjadi train/val + data.yaml")
    split.add_argument("--images", type=Path, required=True)
    split.add_argument("--labels", type=Path, required=True)
    split.add_argument("--out", type=Path, required=True)
    split.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    split.add_argument("--val-ratio", type=float, default=0.2)
    split.add_argument("--seed", type=int, default=42)

    subset = sub.add_parser("subset", help="Pilih subset crop kartu yang seimbang untuk anotasi Stage 2")
    subset.add_argument("--crops-csv", type=Path, required=True)
    subset.add_argument("--crop-images", type=Path, required=True)
    subset.add_argument("--out", type=Path, required=True)
    subset.add_argument("--limit", type=int, default=500)
    subset.add_argument("--per-source-limit", type=int, default=15)
    subset.add_argument("--min-side", type=int, default=48)
    subset.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.command == "pool":
        overrides: dict[str, str] = {}
        for item in args.override:
            if "=" not in item:
                parser.error(f"--override harus format KEY=MERCHANT: {item!r}")
            key, value = item.split("=", 1)
            overrides[key.strip()] = value.strip()
        entries = dataset.collect_pool(
            args.source, args.out, merchants=args.merchant, merchant_overrides=overrides
        )
        breakdown = Counter(str(entry.get("merchant", "unknown")) for entry in entries)
        print(f"Pool: {len(entries)} gambar unik -> {args.out / 'images'}")
        print("Merchant: " + ", ".join(f"{name}={count}" for name, count in sorted(breakdown.items())))
        print(f"Manifest: {args.out / 'manifest.csv'}")
        return 0
    if args.command == "import-labels":
        count = dataset.import_labels_by_hash(
            args.pool_images, args.labels_out, args.source_images, args.source_labels
        )
        print(f"Label diimpor: {count} -> {args.labels_out}")
        return 0
    if args.command == "subset":
        selected = dataset.select_crops(
            args.crops_csv,
            args.crop_images,
            args.out,
            limit=args.limit,
            per_source_limit=args.per_source_limit,
            min_side=args.min_side,
            seed=args.seed,
        )
        print(f"Crop terpilih: {len(selected)} -> {args.out / 'images'}")
        print(f"Manifest: {args.out / 'selected.csv'}")
        return 0
    classes = schema.stage_classes(args.stage)
    summary = dataset.split_dataset(
        args.images, args.labels, args.out, classes, val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"Split selesai: {summary}")
    print(f"data.yaml: {args.out / 'data.yaml'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
