# OCR text benchmark v1

`ocr_text_v1.json` is an **oracle-box** OCR text benchmark: 16 val crops from the refined Stage-2 split (240/60) that cover rare classes, 75 text boxes total, with one ground-truth string per box.

- product_name: 16
- normal_price: 13
- promo_price: 16
- unit_label: 2
- discount_badge: 10
- promo_badge: 10
- bundle_badge: 8

Each element stores `id`, `crop`, `class_name`, pixel `box` (in the crop image), and `text`. The runner crops the oracle box (no detection) and runs RapidOCR on it, so the score isolates OCR text accuracy from Stage-2 detection accuracy.

Known limitation: one annotated `bundle_badge` box on `169d4a24078a2c9e__card_13` covers the Downy product packaging rather than a badge; it is listed under `skipped_elements` and excluded from scoring. Some label boxes cut off a character at the edge; price scoring is numeric so it is not affected, text scoring may be.

Run:

```powershell
python -X utf8 -m research.layout_ocr.ocr_bench predict --gt research\layout_ocr\benchmarks\ocr_text_v1.json --images-dir research\layout_ocr\data\stage2\images\val --out hasil\ocr_pred_v1.json
python -X utf8 -m research.layout_ocr.ocr_bench score --gt research\layout_ocr\benchmarks\ocr_text_v1.json --pred hasil\ocr_pred_v1.json --out hasil\ocr_score_v1.json
```

Images live under `research/layout_ocr/data/stage2/images/val` (gitignored; fetch via the dataset release or regenerate locally).

## Baseline v1 (2026-12-30)

RapidOCR `PP-OCRv6_det_small` + `PP-OCRv6_rec_small` on the oracle boxes, no padding/upscale.

- Initial baseline (full detection+rec on every box): **30/75 matched (40.0%)**, mean char similarity 0.639, mean token F1 0.569.
- Current pipeline (`RapidOCRText` class-aware mode: rec-only first for prices, full layout for multiline classes, smart badge fallback, positional fragment ordering; robust `parse_rupiah`): **64/75 matched (85.3%)**, mean char similarity 0.924, mean token F1 0.881. Old baseline predictions rescored with the updated alpha/digit token normalization: 33/75 (44.0%).

| Class | Boxes | Matched | Accuracy | Char sim | Token F1 |
| --- | --- | --- | --- | --- | --- |
| product_name | 16 | 15 | 93.8% | 0.962 | 0.909 |
| unit_label | 2 | 2 | 100.0% | 1.000 | 1.000 |
| discount_badge | 10 | 7 | 70.0% | 0.926 | 0.927 |
| promo_price | 16 | 16 | 100.0% | 0.869 | 0.835 |
| promo_badge | 10 | 8 | 80.0% | 0.991 | 0.900 |
| bundle_badge | 8 | 4 | 50.0% | 0.806 | 0.742 |
| normal_price | 13 | 12 | 92.3% | 0.950 | 0.921 |

Remaining misses are mostly small multi-line badges (`2 Lebih Hemat`, `BELI 2 GRATIS 1`), badge text cut by the GT box edge (`MEMBER HEMA`), one strikethrough price misread (19.900 → 19.000) and one blurry product name.

## Annotation pilot v1 (Muse vs DeepSeek)

`annotation_pilot_v1/` tests two vision models as from-scratch annotators on the same 16 crops (92 silver-reference GT boxes, 75 with text; one known mislabeled `bundle_badge` excluded). Both saw raw PNGs only, with the same prompt, and were scored with `annotation_bench.py`.

| Model | Pred | TP | FP | FN | F1 @ IoU 0.5 | mIoU | Text matched/scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1 Free | 119 | 34 | 85 | 58 | 0.322 | 0.635 | 20/22 |
| DeepSeek V4.1 Flash | 128 | 49 | 79 | 43 | **0.445** | **0.713** | **36/39** |

DeepSeek is better on prominent `product_name`/`promo_price` boxes, but both have coarse price localization, both split many `unit_label` boxes while GT keeps sizes inside `product_name`, and both confuse `promo_badge` with `bundle_badge`. Verdict: DeepSeek is the only candidate for a reviewed prelabel workflow; neither is ready as direct training GT. Details, per-class table, IoU sensitivity, and error examples are in `annotation_pilot_v1/README.md`.

Score command:

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --out hasil\annotation_pilot_score.json
```

Scoring is pure Python (no heavy inference); the vision-model calls were one-off external runs, with raw predictions committed under `annotation_pilot_v1/`.
