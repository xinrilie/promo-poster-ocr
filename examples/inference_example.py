#!/usr/bin/env python
"""Inference example for promo-poster-ocr.

Usage:
    python examples/inference_example.py examples/sample_poster.jpg --stage1 runs/stage1_yolo11n/weights/best.onnx --stage2 runs/stage2_yolo11n/weights/best.onnx
"""
import argparse
import json
import sys
from pathlib import Path

# Add research package to path if running from examples/
if __name__ == "__main__":
    repo_root = Path(__file__).parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from research.layout_ocr import pipeline, evaluate
from research.layout_ocr.run_pipeline import load_bgr


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to promo poster image")
    parser.add_argument("--stage1", required=True, help="Stage 1 weights (.pt or .onnx)")
    parser.add_argument("--stage2", required=True, help="Stage 2 weights (.pt or .onnx)")
    parser.add_argument("--stage1-imgsz", type=int, default=1024, help="Stage 1 input size")
    parser.add_argument("--stage2-imgsz", type=int, default=640, help="Stage 2 input size")
    parser.add_argument("--min-card-conf", type=float, default=0.25, help="Min card confidence")
    parser.add_argument("--min-element-conf", type=float, default=0.25, help="Min element confidence")
    parser.add_argument("--out", help="Output JSON path (default: print to stdout)")
    args = parser.parse_args(argv)

    stage1 = pipeline.UltralyticsDetector(args.stage1, "stage1", imgsz=args.stage1_imgsz)
    stage2 = pipeline.UltralyticsDetector(args.stage2, "stage2", imgsz=args.stage2_imgsz)
    ocr = pipeline.RapidOCRText()

    analysis = pipeline.analyze_poster(
        load_bgr(args.image),
        stage1,
        stage2,
        ocr,
        min_card_confidence=args.min_card_conf,
        min_element_confidence=args.min_element_conf,
    )
    pairs = evaluate.extract_pairs(analysis)

    result = {"analysis": analysis, "pairs": pairs}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
