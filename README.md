# Promo Poster OCR

**Hierarchical 2-stage layout detection + OCR for dense Indonesian retail promo posters.**

![Status](https://img.shields.io/badge/status-research%20in%20progress-yellow)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLO11n](https://img.shields.io/badge/detection-YOLO11n-orange)
![OCR](https://img.shields.io/badge/OCR-RapidOCR%20ONNX-green)
![Tests](https://img.shields.io/badge/tests-132%20passing-brightgreen)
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
| Stage 2 annotation set | 310 card crops (315 label files incl. 5 empty/outside-manifest, 1,464 boxes) |
| Stage 2 prelabel v3 | 1,194 draft boxes across 300 crops |
| Tests | 132 layout + pipeline tests |
| OCR text benchmark | 16 val crops / 75 oracle boxes (85.3% match after OCR fixes; baseline 40.0%) |
| Stage 2 grouped honest eval | Colab T4 retrain on `v0.4.2` (251 train / 59 val crops, 23/6 posters, 0 overlap; 10 hard examples in train): **80.8% mAP@0.5 / 58.9% mAP@50-95**, P 87.1% / R 77.2%; leaky v0.4.1 baseline on same split 94.3% / 71.1%; OCR oracle-box on T4 85.3% (64/75) |
| Annotation pilot | 16 crops / 93 adjudicated boxes (74 with text): model v2 F1 0.923 (leaky val) vs DeepSeek 0.471 vs Muse 0.330 @ IoU 0.5 (original 92-box GT: v2 0.917 / DeepSeek 0.445 / Muse 0.322) |
| Taxonomy audit + label fixes | 1,464 boxes after strict clean-`product_image`, per-crop `unit_label`, `price_too_tall`, and 10 hard-example annotations (`BELI 2 HANYA`, multi-line badges, overlapped/clean `product_image`): 0 high; 4 medium (only `normal_price` tall on four `edae...` skincare cards, verified valid large text); 0 unit-label/name overlaps or oversized unit labels; 0 nested labels in `product_image`; 25 review (15 missing `product_image`, 5 empty crops, 5 outside manifest); backups + splits synced |

Latest release: **[v0.4.2](https://github.com/xinrilie/promo-poster-ocr/releases/tag/v0.4.2)** — 310-crop dataset (1,464 boxes incl. 10 hard examples), grouped T4 Stage-2 weight (`stage2_best.pt`: 80.8% mAP@0.5 / 58.9% mAP@50-95 on 59 honest grouped-val crops), `stage1_best.pt` unchanged, and source. **[v0.4.1](https://github.com/xinrilie/promo-poster-ocr/releases/tag/v0.4.1)** remains available for the older 300-crop dataset + v0.3.0 weights (leaky refined val-60: 92.5% / 70.2%).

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
- **Stage-2 legacy split leaks posters**: all 60 val crops come from 25 posters that also appear in train. The reported 92.5% mAP@0.5 / 70.2% mAP@50-95 is an in-poster sanity check, not generalization. On the poster-grouped split (59 val crops, 6 unseen posters) the grouped T4 retrain scores **80.8% mAP@0.5 / 58.9% mAP@50-95** (P 87.1%, R 77.2%). Weak classes on honest val: `promo_badge` AP50-95 30.8% / AP50 39.5% (10 boxes), `discount_badge` AP50 79.5% (5 boxes); `unit_label` and `bundle_badge` have 0 val instances, so their grouped metrics are not measured yet.
- **OCR text on tight boxes needed class-aware handling**: initial oracle-box benchmark was 40.0% (30/75) because full RapidOCR detection returns empty on tight boxes and split prices were misparsed. After rec-only price OCR, full-layout multiline OCR, smart badge fallback, positional fragment ordering, and a noise-tolerant `parse_rupiah`, it reaches **85.3% (64/75)** (prices 92–100%, product_name 93.8%; weak spot remains tiny multi-line badges at 50–70%). See `research/layout_ocr/benchmarks/`.
- **Annotation pilot (16 crops, leaky val):** against the original 92-box silver GT our Stage-2 YOLO + RapidOCR v2 reaches F1 0.917 / mIoU 0.863 / text 53/75 end-to-end vs DeepSeek 0.445 / 0.713 / 36/75 and Muse 0.322 / 0.635 / 20/75. After visual adjudication (93 boxes, 74 with text; strict rules in `TAXONOMY.md`) and post-processing (same-class dedupe, drop labels nested inside `product_image`, `needs_review` flags), v2 scores F1 0.923 / mIoU 0.859 / text 54/74 vs DeepSeek 0.471 / 0.715 / 36/74 and Muse 0.330 / 0.639 / 20/74. The 16 crops come from val-60 whose posters overlap train, so these are optimistic references, not generalization. Remaining model errors: adjacent price lines merged, two-line `unit_label` box too large, missed small badge/price, 5 extras (0 duplicate / 2 wrong-class / 3 hallucinated), 12/66 text mismatches; 14/89 predictions flagged `needs_review`. VLMs are not ready as direct GT; DeepSeek is the only VLM worth considering for text on hard crops. See `research/layout_ocr/benchmarks/annotation_pilot_v1/`.
- `product_image` is manual (no prelabel heuristic).
- Badge ambiguity: phrases like "2 Lebih Hemat" can appear as either promo or bundle badge depending on card context.

## Contributing

Contributions welcome — especially annotated posters from Alfamart, Alfamidi, and Indomaret, and evaluation on new layouts. Open an issue or PR with dataset notes or heuristic improvements.

## License

Code in this repository is MIT-licensed (see [LICENSE](LICENSE)).
YOLO11n via Ultralytics is **AGPL-3.0**; RapidOCR / PP-OCRv6 is **Apache-2.0**. Review the Ultralytics license before commercial deployment.
