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
| Tests | 109 layout + pipeline tests |
| OCR text benchmark | 16 val crops / 75 oracle boxes (85.3% match after OCR fixes; baseline 40.0%) |
| Annotation pilot | 16 crops / 92 boxes: model kita F1 0.889 (leaky val) vs DeepSeek 0.445 vs Muse 0.322 @ IoU 0.5 |

Latest release: **[v0.4.1](https://github.com/xinrilie/promo-poster-ocr/releases/tag/v0.4.1)** — refined 300-crop dataset (21 Stage-2 label files fixed) + Stage-2 weights from v0.3.0 (best aggregate on refined val-60: 92.5% mAP@0.5, 70.2% mAP@50-95).

Data, weights, and runs are gitignored. See the workflow to regenerate them locally.

## Documentation

- 🔬 **[Full Workflow & Package Guide](research/layout_ocr/README.md)** — dataset prep, annotation, prelabel heuristics, training, evaluation.
- 🏗️ **[Architecture Rationale](research/layout_ocr/docs/architecture.md)** — why hierarchical 2-stage beats flat detection.
- 📊 **[Model Selection](research/layout_ocr/docs/model-selection.md)** — YOLO11n vs DocLayout-YOLO vs PP-Structure.
- 🧪 **[Benchmarks](research/layout_ocr/benchmarks/README.md)** - OCR text benchmark v1 + annotation pilot (model kita vs Muse vs DeepSeek).
- 📓 **[Colab Notebook](research/layout_ocr/colab/train_yolo11n.ipynb)** — T4 training + ONNX export.

## Current Limitations

- Only **1 Alfamart** poster included so far; cross-merchant generalization still to be measured.
- Stage-2 labels received a v0.4.0 audit (21 files refined); newly added posters still need manual review.
- `unit_label` is rare (23 boxes, only 2 in val-60): v0.4.0 retrains lost it, so v0.4.1 keeps the v0.3.0 weights. Needs more examples and a stratified split.
- **Stage-2 split leaks posters**: all 60 val crops come from 25 posters that also appear in train. The reported 92.5% mAP@0.5 / 70.2% mAP@50-95 is an in-poster sanity check, not generalization. Use `group_eval` to build a poster-grouped split and retrain before quoting honest metrics.
- **OCR text on tight boxes needed class-aware handling**: initial oracle-box benchmark was 40.0% (30/75) because full RapidOCR detection returns empty on tight boxes and split prices were misparsed. After rec-only price OCR, full-layout multiline OCR, smart badge fallback, positional fragment ordering, and a noise-tolerant `parse_rupiah`, it reaches **85.3% (64/75)** (prices 92–100%, product_name 93.8%; weak spot remains tiny multi-line badges at 50–70%). See `research/layout_ocr/benchmarks/`.
- **Annotation pilot (16 crops / 92 boxes, leaky val):** our Stage-2 YOLO + RapidOCR reaches F1 0.889 / mIoU 0.867 / text 54/75 vs DeepSeek 0.445 / 0.713 / 36/75 and Muse 0.322 / 0.635 / 20/75. The 16 crops come from val-60 whose posters overlap train, so this is an optimistic reference, not generalization. Remaining model errors: adjacent price lines merged, small multiline badge text, strikethrough price misread, 1 duplicate / 3 wrong-class / 9 hallucinated boxes. VLMs are not ready as direct GT; DeepSeek is the only VLM worth considering for text on hard crops. See `research/layout_ocr/benchmarks/annotation_pilot_v1/`.
- `product_image` is manual (no prelabel heuristic).
- Badge ambiguity: phrases like "2 Lebih Hemat" can appear as either promo or bundle badge depending on card context.

## Contributing

Contributions welcome — especially annotated posters from Alfamart, Alfamidi, and Indomaret, and evaluation on new layouts. Open an issue or PR with dataset notes or heuristic improvements.

## License

Code in this repository is MIT-licensed (see [LICENSE](LICENSE)).
YOLO11n via Ultralytics is **AGPL-3.0**; RapidOCR / PP-OCRv6 is **Apache-2.0**. Review the Ultralytics license before commercial deployment.
