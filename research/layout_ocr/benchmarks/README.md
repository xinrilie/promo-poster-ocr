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

## Annotation pilot v1 (Muse vs DeepSeek vs model kita)

`annotation_pilot_v1/` compares two vision models (from-scratch, raw PNG + prompt) and our own Stage-2 YOLO + RapidOCR (`predict_annotations.py`, `imgsz=640`, `conf=0.25`) on the same 16 crops (92 silver-reference GT boxes, 75 with text; one known mislabeled `bundle_badge` excluded), scored with `annotation_bench.py`.

| Model | Pred | TP | FP | FN | F1 @ IoU 0.5 | mIoU | Text matched/scored | Text / 75 GT text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1 Free | 119 | 34 | 85 | 58 | 0.322 | 0.635 | 20/22 | 20/75 |
| DeepSeek V4.1 Flash | 128 | 49 | 79 | 43 | **0.445** | **0.713** | **36/39** | 36/75 |
| Model kita (YOLO Stage-2 + RapidOCR) | 97 | 84 | 13 | 8 | **0.889** | **0.867** | 54/68 | **54/75** |

**Caveat:** the 16 crops come from val-60 whose posters overlap Stage-2 train, and our model was trained on them while the VLMs were zero-shot — so 0.889 is an optimistic reference on this set, not a generalization score. Honest metrics need the poster-grouped retrain/eval (`colab_full_run.py`).

Our model is far ahead on this set, including `discount_badge`, `unit_label`, and `normal_price` where the VLMs fail, but it still has 8 misses and 13 extras (1 duplicate, 3 wrong class, 9 hallucinated) and 14/68 text mismatches: adjacent price lines merged into one box, multiline/small badge text (`2 Lebih Hemat` → `2Lobin`, `BELI 2 GRATIS 1` → `GRATL 1`), a strikethrough price misread (`19.900` → `19.000`), and one tall `product_name` box. The VLMs still confuse `promo_badge` with `bundle_badge` and split many `unit_label` boxes that GT keeps inside `product_name`. Verdict: DeepSeek is the better VLM (not usable as direct GT), but our own model is the right prelabel source for new data — with human review and the taxonomy rules fixed first. Details, per-class table, IoU sensitivity, and error examples are in `annotation_pilot_v1/README.md`.

Score command:

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --pred ocr_model=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model.json --out hasil\annotation_pilot_score.json
```

Scoring is pure Python (no heavy inference); the vision-model calls were one-off external runs, with raw predictions committed under `annotation_pilot_v1/`.
