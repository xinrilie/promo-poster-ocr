# Promo Poster OCR

**Hierarchical 2-stage layout detection + OCR for dense Indonesian retail promo posters.**

![Status](https://img.shields.io/badge/status-research%20in%20progress-yellow)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLO11n](https://img.shields.io/badge/detection-YOLO11n-orange)
![OCR](https://img.shields.io/badge/OCR-RapidOCR%20ONNX-green)
![Tests](https://img.shields.io/badge/tests-70%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT%20(code)%20%2F%20AGPL--3.0%20(YOLO)-lightgrey)

Retail promo posters (Alfamart, Alfamidi, Indomaret) pack 20–30 products per page with overlapping prices, badges, and variant labels. Plain OCR reads the text, but **product–price pairing breaks** under proximity heuristics. This project detects layout first, then OCRs only the right regions.

## Pipeline

```mermaid
flowchart LR
    P[Promo poster] --> S1[Stage 1 YOLO11n<br/>product_card / header_banner / footer_info]
    S1 --> C[Crop each product card]
    C --> S2[Stage 2 YOLO11n<br/>8 element classes]
    S2 --> O[OCR text classes only<br/>RapidOCR PP-OCRv6 ONNX]
    O --> J[JSON: cards → elements → product-price pairs]
```

| Stage | Classes | Output |
| --- | --- | --- |
| Stage 1 — layout | `product_card`, `header_banner`, `footer_info` | Card crops |
| Stage 2 — per-card elements | `product_name`, `product_image`, `normal_price`, `promo_price`, `unit_label`, `discount_badge`, `promo_badge`, `bundle_badge` | Element boxes per card |

Association comes from **parent card + element class**, not nearest-text heuristics.

## Highlights

- **Free & open-source** — YOLO11n (Ultralytics) + RapidOCR (Apache-2.0), no cloud OCR API.
- **Colab-trainable** — T4 GPU notebook included; export ONNX for local CPU inference.
- **Smart prelabeling** — RapidOCR + layout heuristics draft Stage-2 boxes, calibrated on 90 annotated crops (miss=11 / extra=31 vs baseline 32/50).
- **Human-in-the-loop annotation** — OpenCV annotator with prelabel drafts, undo, delete, class hotkeys.
- **Reproducible splitting & evaluation** — deterministic train/val split, per-class mAP support, product–price pairing F1.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -X utf8 -m pytest research/layout_ocr -q
```

Inference (after training / exporting weights):

```python
from research.layout_ocr import pipeline, evaluate
from research.layout_ocr.run_pipeline import load_bgr

stage1 = pipeline.UltralyticsDetector("stage1_best.onnx", "stage1", imgsz=1024)
stage2 = pipeline.UltralyticsDetector("stage2_best.onnx", "stage2", imgsz=640)
ocr = pipeline.RapidOCRText()

analysis = pipeline.analyze_poster(load_bgr("poster.jpg"), stage1, stage2, ocr)
pairs = evaluate.extract_pairs(analysis)
print(pairs)
```

See [`examples/inference_example.py`](examples/inference_example.py) for a runnable CLI wrapper.

Training: upload the dataset from `prepare_dataset split` to Google Drive and run [`research/layout_ocr/colab/train_yolo11n.ipynb`](research/layout_ocr/colab/train_yolo11n.ipynb).

## Dataset Snapshot

| Item | Count |
| --- | --- |
| Source posters | 29 (13 Indomaret, 15 Alfamidi, 1 Alfamart) |
| Stage 1 labels | 568 `product_card` boxes, split 23 train / 6 val |
| Stage 2 annotation set | 300 card crops (all annotated, 1,429 boxes) |
| Stage 2 prelabel v3 | 1,194 draft boxes across 300 crops |
| Tests | 70 layout + pipeline tests |

Latest release: **[v0.4.1](https://github.com/xinrilie/promo-poster-ocr/releases/tag/v0.4.1)** — refined 300-crop dataset (21 Stage-2 label files fixed) + Stage-2 weights from v0.3.0 (best aggregate on refined val-60: 92.5% mAP@0.5, 70.2% mAP@50-95).

Data, weights, and runs are gitignored. See the workflow to regenerate them locally.

## Documentation

- 🔬 **[Full Workflow & Package Guide](research/layout_ocr/README.md)** — dataset prep, annotation, prelabel heuristics, training, evaluation.
- 🏗️ **[Architecture Rationale](research/layout_ocr/docs/architecture.md)** — why hierarchical 2-stage beats flat detection.
- 📊 **[Model Selection](research/layout_ocr/docs/model-selection.md)** — YOLO11n vs DocLayout-YOLO vs PP-Structure.
- 📓 **[Colab Notebook](research/layout_ocr/colab/train_yolo11n.ipynb)** — T4 training + ONNX export.

## Current Limitations

- Only **1 Alfamart** poster included so far; cross-merchant generalization still to be measured.
- Stage-2 labels received a v0.4.0 audit (21 files refined); newly added posters still need manual review.
- `unit_label` is rare (23 boxes, only 2 in val-60): v0.4.0 retrains lost it, so v0.4.1 keeps the v0.3.0 weights. Needs more examples and a stratified split.
- `product_image` is manual (no prelabel heuristic).
- Badge ambiguity: phrases like "2 Lebih Hemat" can appear as either promo or bundle badge depending on card context.

## Contributing

Contributions welcome — especially annotated posters from Alfamart, Alfamidi, and Indomaret, and evaluation on new layouts. Open an issue or PR with dataset notes or heuristic improvements.

## License

Code in this repository is MIT-licensed (see [LICENSE](LICENSE)).
YOLO11n via Ultralytics is **AGPL-3.0**; RapidOCR / PP-OCRv6 is **Apache-2.0**. Review the Ultralytics license before commercial deployment.
