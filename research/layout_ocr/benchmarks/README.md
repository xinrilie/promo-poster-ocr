# OCR text benchmark v1

`ocr_text_v1.json` is an **oracle-box** OCR text benchmark: 16 rare-class crops selected from the old refined Stage-2 val-60 (raw split 240/60), 75 text boxes total, with one ground-truth string per box.

**Grouped-split caveat (2027-01-01):** under the poster-grouped split (`data/stage2_grouped`, 251 train / 74 val) all 16 benchmark crops fall in **train**, because they come from posters used for training. RapidOCR is a pretrained model we did not train, so this benchmark still measures its copy accuracy on annotated oracle boxes. It is **not** a held-out grouped-val text benchmark, and the 6 grouped-val posters have no text GT yet — end-to-end text accuracy on grouped val is N/A.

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

Images originally live under `research/layout_ocr/data/stage2/images/val` (gitignored; fetch via the dataset release or regenerate locally); the Colab eval-only runner collects them from the grouped `val`/`train` image folders into a merged benchmark directory.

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

`annotation_pilot_v1/` compares two vision models (from-scratch, raw PNG + prompt) and our own Stage-2 YOLO + RapidOCR (`predict_annotations.py`, `imgsz=640`, `conf=0.25`) on the same 16 rare-class crops. Two GT versions are tracked:

- `gt.json` — 92 silver-reference boxes from refined v0.4.1 labels, 75 with text (one known mislabeled `bundle_badge` excluded). Kept unchanged.
- `gt_adjudicated.json` — 93 boxes, 74 with text (`1.2-adjudicated`), after visual adjudication 2026-12-31 and strict clean-`product_image` revision 2027-01-01 following `TAXONOMY.md` (2 missing `product_image` boxes; full-band `Beli 2 Harga/pck`; split two-line variant/unit label from `Rp 6.900` price; removed packaging-printed badges `LEBIH HEMAT 25%` and `EXTRA ISI 35%`; shrunk `c87e...card_04` `product_image` so `normal_price` `17.900` is not nested).

Skor awal terhadap `gt.json` (92 box):

| Model | Pred | TP | FP | FN | F1 @ IoU 0.5 | mIoU | Text matched/scored | Text / 75 GT text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1 Free | 119 | 34 | 85 | 58 | 0.322 | 0.635 | 20/22 | 20/75 |
| DeepSeek V4.1 Flash | 128 | 49 | 79 | 43 | 0.445 | 0.713 | 36/39 | 36/75 |
| Model kita v1 | 97 | 84 | 13 | 8 | 0.889 | 0.867 | 54/68 | 54/75 |

Setelah adjudikasi GT (revisi aturan ketat) + post-processing model v2 (dedupe box sekelas, buang semua label non-`product_image` di dalam `product_image`, flag `needs_review`):

| Model | Pred | TP | FP | FN | F1 @ IoU 0.5 | mIoU | Text matched/scored | Text / 74 GT text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1 Free | 119 | 35 | 84 | 58 | 0.330 | 0.639 | 20/22 | 20/74 |
| DeepSeek V4.1 Flash | 128 | 52 | 76 | 41 | 0.471 | 0.715 | 36/39 | 36/74 |
| Model kita v1 | 97 | 84 | 13 | 9 | 0.884 | 0.859 | 54/66 | 54/74 |
| Model kita v2 | 89 | 84 | 5 | 9 | **0.923** | **0.859** | **54/66** | **54/74** |

**Caveat:** the 16 crops come from val-60 whose posters overlap Stage-2 train, and our model was trained on them while the VLMs were zero-shot — so 0.923 is an optimistic reference on this set, not a generalization score. Honest metrics need the poster-grouped retrain/eval (`colab_full_run.py`). Adjudicated GT is still a one-reviewer silver reference, not gold.

Model v2 improves over v1 on adjudicated GT (F1 0.884 → 0.923, extras 13 → 5, duplicates 1 → 0; v2 on original `gt.json`: F1 0.917, 6 FP, 9 FN, mIoU 0.863, text 53/75). It still misses 9 boxes (adjacent price lines merged on `0b3b...card_04`, `15.600`/`BELI 4 HANYA` on `ac4a...card_31`, tall TRESEMME `product_name`, bottom variant/unit boxes on `169d...card_06`, tight 17.900 box on `c87e...card_04`) and has 5 extras (2 wrong-class, 3 hallucinated; all on `0b3b...card_04` and `169d...card_06`). 14/89 predictions are flagged `needs_review`. The VLMs still confuse `promo_badge` with `bundle_badge` and split many `unit_label` boxes that GT keeps inside `product_name`. Verdict: DeepSeek is the better VLM (not usable as direct GT), while our model is the right prelabel source — with human review of `needs_review` and taxonomy rules from `annotation_pilot_v1/TAXONOMY.md`. Details and per-class tables: `annotation_pilot_v1/README.md`.

Score commands:

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt_adjudicated.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --pred ocr_model_v1=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model.json --pred ocr_model_v2=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model_v2.json --out research\layout_ocr\benchmarks\annotation_pilot_v1\score_adjudicated.json
```

Scoring is pure Python (no heavy inference); the vision-model calls were one-off external runs, with raw predictions committed under `annotation_pilot_v1/`.
