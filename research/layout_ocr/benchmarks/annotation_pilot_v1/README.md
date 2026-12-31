# Annotation pilot v1 — Muse vs DeepSeek (from scratch)

**Date:** 2026-12-31
**Models:** DeepSeek V4.1 Flash 1214 Free (`opencode/deepseek-v4.1-flash-free`) vs Muse Ember 1.1 Free (`opencode/muse-ember-1.1-free`).

## Setup

- **Sample:** the same 16 rare-class val crops used by `ocr_text_v1` (product cards from Alfamart/Alfamidi/Indomaret). 92 GT boxes, 75 with OCR text.
- **Input:** raw crop PNGs only. No labels, prelabels, GT, OCR output, or other files; both models ran independently with the same prompt (`prompt_template.md`).
- **Output:** one JSON list of `{crop, class_name, box, text}` for the 8 Stage-2 classes.
- **Reference:** `gt.json` built from refined v0.4.1 val labels (silver reference, **not** absolute truth). One documented mislabeled `bundle_badge` box (packaging on `169d4a24078a2c9e__card_13`) is excluded.
- **Scoring:** `annotation_bench score` — greedy one-to-one matching per crop/class at IoU >= 0.5; text scoring follows `ocr_bench` (numeric prices, fuzzy product_name, exact normalized badges/unit_label) on matched same-class boxes that have GT text.

Files: `gt.json`, `prompt_template.md`, `predictions_muse.json`, `predictions_deepseek.json`, `score.json`.
Images are gitignored; copy the 16 PNGs from `data/stage2/images/val/` (or the v0.4.1 release) next to a local input folder.

## Overall (IoU >= 0.5)

| Model | Pred | TP | FP | FN | Precision | Recall | F1 | mean IoU | Duplicate | Wrong class | Hallucinated | Text matched/scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1 Free | 119 | 34 | 85 | 58 | 0.286 | 0.370 | **0.322** | 0.635 | 0 | 3 | 82 | 20/22 (90.9%) |
| DeepSeek V4.1 Flash | 128 | 49 | 79 | 43 | 0.383 | 0.533 | **0.445** | 0.713 | 0 | 4 | 75 | 36/39 (92.3%) |

- Both returned valid JSON for all 16/16 crops, with **0 invalid predictions and 0 duplicates**.
- Text quality on boxes they did localize is high: char similarity 0.958 (Muse) / 0.950 (DeepSeek), token F1 0.943 / 0.951. Counting all 75 GT text boxes (unmatched = missing), text is delivered for **20/75 (26.7%)** by Muse and **36/75 (48.0%)** by DeepSeek.
- Text misses: both truncated `INDOFOOD Kecap Manis 520ml/725g pch` to `INDOFOOD Kecap Manis`; Muse omitted `2x200's pck` from the LARISST name; DeepSeek read `HEMAT HINGGA 40%` as `HEMAT 40%` and omitted `350/300g pch semua varian` from LIFEBUOY.

## Per class

| Class | GT | Muse pred | Muse TP | Muse F1 | Muse mIoU | DeepSeek pred | DeepSeek TP | DeepSeek F1 | DeepSeek mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| product_name | 16 | 16 | 9 | 0.56 | 0.57 | 17 | 13 | 0.79 | 0.71 |
| product_image | 17 | 25 | 12 | 0.57 | 0.68 | 25 | 10 | 0.48 | 0.77 |
| normal_price | 13 | 12 | 0 | 0.00 | 0.00 | 13 | 3 | 0.23 | 0.66 |
| promo_price | 16 | 18 | 6 | 0.35 | 0.65 | 17 | 13 | 0.79 | 0.70 |
| unit_label | 2 | 22 | 0 | 0.00 | 0.00 | 31 | 0 | 0.00 | 0.00 |
| discount_badge | 10 | 9 | 5 | 0.53 | 0.61 | 9 | 6 | 0.63 | 0.69 |
| promo_badge | 10 | 11 | 1 | 0.10 | 0.60 | 12 | 3 | 0.27 | 0.70 |
| bundle_badge | 8 | 6 | 1 | 0.14 | 0.68 | 4 | 1 | 0.17 | 0.74 |
| **Total** | **92** | **119** | **34** | **0.32** | **0.635** | **128** | **49** | **0.45** | **0.713** |

## IoU threshold sensitivity

F1 is very sensitive to box tightness. At a loose 0.2 threshold both models look similar; from 0.4 upward DeepSeek is clearly ahead.

| IoU >= | Muse F1 | Muse TP | DeepSeek F1 | DeepSeek TP |
| ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.664 | 70 | 0.673 | 74 |
| 0.30 | 0.578 | 61 | 0.645 | 71 |
| 0.40 | 0.464 | 49 | 0.582 | 64 |
| **0.50** | **0.322** | **34** | **0.445** | **49** |
| 0.60 | 0.142 | 15 | 0.364 | 40 |
| 0.75 | 0.057 | 6 | 0.136 | 15 |

Best same-class IoU per GT box: Muse 13 boxes with no class overlap, 18 in (0, 0.3), 27 in [0.3, 0.5), 34 >= 0.5. DeepSeek: 12, 9, 22, 49. So 27/58 Muse misses and 22/43 DeepSeek misses are **near misses** (box too loose/tight or shifted), not missed objects.

## What the misses actually are

1. **`unit_label` is mostly a taxonomy mismatch, not hallucination.** The prompt asks for unit/weight/volume text, so both models split out package sizes (22 and 31 boxes: `170ml`, `30g`, `310ml btl`, `24x600ml`, `2ply 60's`, ...). GT v0.4.1 keeps most sizes inside `product_name` and only has 2 `unit_label` boxes in these 16 crops. Training directly on these predictions would teach duplicate boxes unless the convention is fixed first.
2. **`promo_badge` vs `bundle_badge` remains ambiguous.** Both models labeled `BELI 2 GRATIS 1` as `promo_badge` while GT says `bundle_badge` (Muse 2 boxes, DeepSeek 3 boxes including `BELI 4 HANYA`). The prompt rule (quantity/extra => `bundle_badge`) was not consistently followed.
3. **`normal_price` localization is weak in both.** Muse 0/13, DeepSeek 3/13 at IoU 0.5; many predicted boxes overlap 0.2-0.49 or select the wrong small price line. DeepSeek is much better at the main `promo_price` (13/16 vs 6/16) and `product_name` (13/16 vs 9/16).
4. **`product_image` convention differs.** Muse splits packaging into more boxes (12 TP, mIoU 0.68); DeepSeek has tighter boxes when matched (mIoU 0.77) but more missed packages (10 TP). GT itself sometimes boxes one product region, sometimes separate packages.
5. **GT is silver reference.** Examples: `169d4a24078a2c9e__card_06` has `unit_label` [6, 297, 204, 353] overlapping `promo_price` [112, 321, 203, 353] and covering "Var. Keratin Smth Mask 30g Rp"; some `normal_price` GT boxes include extra text (" /2 btl"); `product_name` boxes include/exclude variant lines inconsistently. Extra boxes from the models should be visually reviewed before calling them errors.

## Verdict

- **DeepSeek wins this pilot** on every headline metric: F1 0.445 vs 0.322, mIoU 0.713 vs 0.635, text 36 vs 20 matched at ~92% vs ~91% accuracy, and roughly 2x TP on promo_price/product_name. It is the only one of the two worth considering for a prelabel workflow.
- **Neither is ready to replace human annotation or be used as training GT directly.** Under the strict IoU 0.5 criterion DeepSeek matches only 49/92 GT boxes and adds 79 extra boxes; price/badge localization and taxonomy (unit_label, promo/bundle) need review.
- **Before any re-annotation/retrain:** write one unambiguous `unit_label` rule, add a gold adjudication on these 16 crops (or a larger 30-40 crop adjudicated set), and only then use DeepSeek prelabels + human review. Muse is not recommended for annotation.
- The honest model-level decision still needs the poster-grouped Stage-2 retrain/eval (`colab_full_run.py`); this pilot only compares annotation sources.

## Re-run

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --out hasil\annotation_pilot_score.json
```

Use `--iou 0.3` etc. for the threshold sensitivity table. Scoring is pure Python and lightweight.
