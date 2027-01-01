# Annotation pilot v1 — Muse vs DeepSeek vs model kita

**Date:** 2026-12-31 (revised 2027-01-01, strict clean-`product_image` taxonomy)
**Models:** DeepSeek V4.1 Flash 1214 Free (`opencode/deepseek-v4.1-flash-free`), Muse Ember 1.1 Free (`opencode/muse-ember-1.1-free`), dan model kita Stage-2 YOLO `weights/stage2_best.pt` + `RapidOCRText`.

## Setup

- **Sample:** the same 16 rare-class val crops used by `ocr_text_v1` (product cards from Alfamart/Alfamidi/Indomaret). 92 GT boxes, 75 with OCR text.
- **Input:** raw crop PNGs only. No labels, prelabels, GT, OCR output, or other files; both VLMs ran independently with the same prompt (`prompt_template.md`).
- **Output:** one JSON list of `{crop, class_name, box, text}` for the 8 Stage-2 classes.
- **Our model:** `predict_annotations.py --imgsz 640 --conf 0.25` → Stage-2 boxes + per-box OCR (same schema plus `confidence`).
- **Reference:** `gt.json` built from refined v0.4.1 val labels (92 boxes; silver reference, **not** absolute truth). One documented mislabeled `bundle_badge` box (packaging on `169d4a24078a2c9e__card_13`) is excluded. `gt_adjudicated.json` version `1.2-adjudicated` (93 boxes, 74 with text) fixes 4 silver-reference issues from the 2026-12-31 visual review and applies the strict 2027-01-01 clean-`product_image` rule using `TAXONOMY.md`; `gt.json` is kept unchanged.
- **Scoring:** `annotation_bench score` — greedy one-to-one matching per crop/class at IoU >= 0.5; text scoring follows `ocr_bench` (numeric prices, fuzzy product_name, exact normalized badges/unit_label) on matched same-class boxes that have GT text.

Files: `gt.json`, `gt_adjudicated.json`, `TAXONOMY.md`, `prompt_template.md`, `predictions_muse.json`, `predictions_deepseek.json`, `predictions_ocr_model.json`, `predictions_ocr_model_v2.json`, `score.json`, `score_adjudicated.json`.
Images are gitignored; copy the 16 PNGs from `data/stage2/images/val/` (or the v0.4.1 release) next to a local input folder.

## Skor awal terhadap `gt.json` (92 box; IoU >= 0.5)

| Model | Pred | TP | FP | FN | Precision | Recall | F1 | mean IoU | Dup | Wrong class | Hallucinated | Text matched/scored | Text matched / 75 GT text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1 Free | 119 | 34 | 85 | 58 | 0.286 | 0.370 | **0.322** | 0.635 | 0 | 3 | 82 | 20/22 (90.9%) | 20/75 (26.7%) |
| DeepSeek V4.1 Flash | 128 | 49 | 79 | 43 | 0.383 | 0.533 | **0.445** | 0.713 | 0 | 4 | 75 | 36/39 (92.3%) | 36/75 (48.0%) |
| Model kita (YOLO Stage-2 + RapidOCR) | 97 | 84 | 13 | 8 | 0.866 | 0.913 | **0.889** | 0.867 | 1 | 3 | 9 | 54/68 (79.4%) | **54/75 (72.0%)** |

- All three returned outputs for all 16/16 crops, with **0 invalid predictions**. VLMs had 0 duplicates; our model has 1 duplicate.
- VLM text quality on boxes they localized is high (char similarity 0.958 Muse / 0.950 DeepSeek, token F1 0.943 / 0.951), but they only localized 22 / 39 text boxes. Our model localized 68 text boxes, text accuracy 54/68 (char similarity 0.913, token F1 0.866) and 54/75 end-to-end.
- VLM text misses: both truncated `INDOFOOD Kecap Manis 520ml/725g pch` to `INDOFOOD Kecap Manis`; Muse omitted `2x200's pck` from the LARISST name; DeepSeek read `HEMAT HINGGA 40%` as `HEMAT 40%` and omitted `350/300g pch semua varian` from LIFEBUOY.
- **Caveat (important):** these 16 crops come from the val-60 whose posters also appear in Stage-2 train (poster-level leak). Our model has already seen these posters/styles, while the VLMs were zero-shot. So 0.889 F1 is an **optimistic reference on this set**, not a generalization score. The honest number needs the poster-grouped retrain/eval (`colab_full_run.py`).

## Adjudikasi GT + post-processing (v2, 2026-12-31; revisi 2027-01-01)

`gt.json` tetap disimpan apa adanya (92 box, 75 berteks). `gt_adjudicated.json` versi `1.2-adjudicated` (93 box, 74 berteks) berisi adjudikasi 2026-12-31 lalu direvisi 2027-01-01 mengikuti aturan ketat `product_image` bersih di `TAXONOMY.md`:

1. `525a53e7101ffee2__card_01`: tambah 2 `product_image` (dua bungkus Milton).
2. `c87e937cdc241866__card_04`: `bundle_badge` `Harga/pck` → band penuh `Beli 2 Harga/pck`.
3. `169d4a24078a2c9e__card_06`: `unit_label` yang menelan harga dipecah → `product_name` `Var. Keratin Smth` + `unit_label` `Mask 30g` + `promo_price` `Rp 6.900`.
4. `d88c9373b3cc4bc6__card_06`: hapus badge `LEBIH HEMAT 25%` (teks tercetak di kemasan, tercakup `product_image`; sempat dinormalisasi ke `discount_badge` lalu dibatalkan oleh aturan ketat).
5. `d88c9373b3cc4bc6__card_07`: hapus badge `EXTRA ISI 35%` (teks tercetak di kemasan, tercakup `product_image`).
6. `c87e937cdc241866__card_04`: kecilkan `product_image` `[13, 62, 158, 209]` → `[13, 62, 158, 160]` agar `normal_price` `17.900` `[65, 161, 143, 187]` tidak berada di dalam `product_image`.

`predict_annotations.py` v2 menambah post-processing ringan: dedupe box sekelas yang tumpang tindih (simpan area terbesar), buang semua label non-`product_image` yang berada di dalam prediksi `product_image` (containment >= 0.8; berlaku juga untuk badge dengan teks promo dan label harga), dan tandai `needs_review` (conf < 0.4, teks kosong, harga gagal di-parse/< Rp 100, badge tanpa keyword promo). Prediksi v2 pada 16 crop (dengan filter ketat) = 89 box, 14 ditandai `needs_review`.

| Model | Pred | TP | FP | FN | Precision | Recall | F1 | mean IoU | Text matched/scored | Text / 74 GT text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Ember 1.1 Free | 119 | 35 | 84 | 58 | 0.294 | 0.376 | **0.330** | 0.639 | 20/22 (90.9%) | 20/74 (27.0%) |
| DeepSeek V4.1 Flash | 128 | 52 | 76 | 41 | 0.406 | 0.559 | **0.471** | 0.715 | 36/39 (92.3%) | 36/74 (48.6%) |
| Model kita v1 (sebelum post-processing) | 97 | 84 | 13 | 9 | 0.866 | 0.903 | **0.884** | 0.859 | 54/66 (81.8%) | 54/74 (73.0%) |
| Model kita v2 (post-processing) | 89 | 84 | 5 | 9 | **0.944** | **0.903** | **0.923** | **0.859** | **54/66 (81.8%)** | **54/74 (73.0%)** |

- v2 pada `gt.json` asli (92 box / 75 teks): TP 83 / FP 6 / FN 9, F1 0.917, mIoU 0.863, teks 53/67 (53/75 end-to-end).
- Pada GT adjudikasi revisi, extra v2 = 5 (0 duplikat, 2 wrong_class, 3 hallucinated), missed = 9. F1 naik 0.884 → 0.923 dari v1 karena dedupe + filter label di dalam `product_image` membuang 8 extra (sebagian besar prediksi yang dulu bertumpuk di dalam `product_image`); tidak ada label GT yang dihapus dari hitungan recall karena GT memang bersih.
- GT adjudikasi tetap silver (review satu orang), belum gold; prelabel yang ditandai `needs_review` wajib dicek manusia.

### Per class — model v2 terhadap `gt_adjudicated.json`

| Class | GT | Pred | TP | FP | FN | F1 | mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| product_name | 17 | 16 | 15 | 1 | 2 | 0.909 | 0.909 |
| product_image | 19 | 19 | 18 | 1 | 1 | 0.947 | 0.764 |
| normal_price | 13 | 11 | 10 | 1 | 3 | 0.833 | 0.909 |
| promo_price | 16 | 16 | 15 | 1 | 1 | 0.938 | 0.900 |
| unit_label | 2 | 2 | 1 | 1 | 1 | 0.500 | 0.884 |
| discount_badge | 9 | 9 | 9 | 0 | 0 | 1.000 | 0.849 |
| promo_badge | 9 | 9 | 9 | 0 | 0 | 1.000 | 0.866 |
| bundle_badge | 8 | 7 | 7 | 0 | 1 | 0.933 | 0.839 |
| **Total** | **93** | **89** | **84** | **5** | **9** | **0.923** | **0.859** |

### Sisa error model v2 (terhadap `gt_adjudicated.json`)

- **Missed 9:** dua baris harga berdempetan di `0b3b...card_04` (`Rp 17.000 /2 btl` + `Rp 15.000/2 btl`), 4 box di `169d...card_06` (TRESEMME `product_name`, 1 `product_image`, `product_name` "Var. Keratin Smth", `unit_label` "Mask 30g"), `normal_price` "15.600" + `bundle_badge` "BELI 4 HANYA" di `ac4a...card_31`, dan `normal_price` "17.900" di `c87e...card_04`.
- **Extras 5:** 0 duplikat, 2 wrong_class (`0b3b...card_04` `normal_price` pada region `promo_price` "Rp 15.000r2e"; `169d...card_06` "Mask 30g" sebagai `promo_price`), 3 hallucinated (box `product_image`/`product_name`/`unit_label` terlalu besar di `169d...card_06`). Prediksi yang dulu bersarang di `product_image` (`c87e...card_04` `normal_price` 17.900, `d88c...card_07` `normal_price` "EXTPA35%", `d88c...card_06` badge "LEBIH HEMAT 25%") sekarang dibuang oleh filter.
- **Text 54/66 matched (12 mismatch), char sim 0.913, token F1 0.866**; end-to-end 54/74.
- `needs_review` 14/89: termasuk `Rp 15.000r2e` (dua harga bergabung), `unit_label` 169d, `promo_price` "Mask 30g", badge OCR rusak (`2Lobin`, `GRATL 1`, `2Leih`, `2Lebih`, "2 Pcs", "PWP"), dan box low-confidence.

## Per class — v1 terhadap `gt.json`

| Class | GT | Muse pred | Muse TP | Muse F1 | Muse mIoU | DeepSeek pred | DeepSeek TP | DeepSeek F1 | DeepSeek mIoU | Ours pred | Ours TP | Ours F1 | Ours mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| product_name | 16 | 16 | 9 | 0.56 | 0.57 | 17 | 13 | 0.79 | 0.71 | 16 | 15 | 0.94 | 0.91 |
| product_image | 17 | 25 | 12 | 0.57 | 0.68 | 25 | 10 | 0.48 | 0.77 | 19 | 16 | 0.89 | 0.79 |
| normal_price | 13 | 12 | 0 | 0.00 | 0.00 | 13 | 3 | 0.23 | 0.66 | 13 | 10 | 0.77 | 0.91 |
| promo_price | 16 | 18 | 6 | 0.35 | 0.65 | 17 | 13 | 0.79 | 0.70 | 16 | 15 | 0.94 | 0.90 |
| unit_label | 2 | 22 | 0 | 0.00 | 0.00 | 31 | 0 | 0.00 | 0.00 | 2 | 2 | 1.00 | 0.91 |
| discount_badge | 10 | 9 | 5 | 0.53 | 0.61 | 9 | 6 | 0.63 | 0.69 | 10 | 10 | 1.00 | 0.83 |
| promo_badge | 10 | 11 | 1 | 0.10 | 0.60 | 12 | 3 | 0.27 | 0.70 | 10 | 9 | 0.90 | 0.87 |
| bundle_badge | 8 | 6 | 1 | 0.14 | 0.68 | 4 | 1 | 0.17 | 0.74 | 11 | 7 | 0.74 | 0.86 |
| **Total** | **92** | **119** | **34** | **0.32** | **0.635** | **128** | **49** | **0.45** | **0.713** | **97** | **84** | **0.89** | **0.867** |

## IoU threshold sensitivity (v1 vs `gt.json`)

F1 is very sensitive to box tightness. At a loose 0.2 threshold the two VLMs look similar; from 0.4 upward DeepSeek is clearly ahead. (Our model is evaluated at 0.5 above; add `--pred ocr_model=...` to the score command to reproduce other thresholds.)

| IoU >= | Muse F1 | Muse TP | DeepSeek F1 | DeepSeek TP |
| ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.664 | 70 | 0.673 | 74 |
| 0.30 | 0.578 | 61 | 0.645 | 71 |
| 0.40 | 0.464 | 49 | 0.582 | 64 |
| **0.50** | **0.322** | **34** | **0.445** | **49** |
| 0.60 | 0.142 | 15 | 0.364 | 40 |
| 0.75 | 0.057 | 6 | 0.136 | 15 |

Best same-class IoU per GT box: Muse 13 boxes with no class overlap, 18 in (0, 0.3), 27 in [0.3, 0.5), 34 >= 0.5. DeepSeek: 12, 9, 22, 49. So 27/58 Muse misses and 22/43 DeepSeek misses are **near misses** (box too loose/tight or shifted), not missed objects.

## What the misses actually are (VLMs)

1. **`unit_label` is mostly a taxonomy mismatch, not hallucination.** The prompt asks for unit/weight/volume text, so both models split out package sizes (22 and 31 boxes: `170ml`, `30g`, `310ml btl`, `24x600ml`, `2ply 60's`, ...). GT v0.4.1 keeps most sizes inside `product_name` and only has 2 `unit_label` boxes in these 16 crops. Training directly on these predictions would teach duplicate boxes unless the convention is fixed first.
2. **`promo_badge` vs `bundle_badge` remains ambiguous.** Both models labeled `BELI 2 GRATIS 1` as `promo_badge` while GT says `bundle_badge` (Muse 2 boxes, DeepSeek 3 boxes including `BELI 4 HANYA`). The prompt rule (quantity/extra => `bundle_badge`) was not consistently followed.
3. **`normal_price` localization is weak in both.** Muse 0/13, DeepSeek 3/13 at IoU 0.5; many predicted boxes overlap 0.2-0.49 or select the wrong small price line. DeepSeek is much better at the main `promo_price` (13/16 vs 6/16) and `product_name` (13/16 vs 9/16).
4. **`product_image` convention differs.** Muse splits packaging into more boxes (12 TP, mIoU 0.68); DeepSeek has tighter boxes when matched (mIoU 0.77) but more missed packages (10 TP). GT itself sometimes boxes one product region, sometimes separate packages.
5. **GT is silver reference.** Examples: `169d4a24078a2c9e__card_06` has `unit_label` [6, 297, 204, 353] overlapping `promo_price` [112, 321, 203, 353] and covering "Var. Keratin Smth Mask 30g Rp"; some `normal_price` GT boxes include extra text (" /2 btl"); `product_name` boxes include/exclude variant lines inconsistently. Extra boxes from the models should be visually reviewed before calling them errors.

## Our model v1: remaining errors (review list, sebelum post-processing)

- **Missed 8:** two adjacent price lines merged on `0b3b5747e27eaf77__card_04` (`Rp 17.000 /2 btl` + `Rp 15.000/2 btl` → one `normal_price` box [3, 83, 90, 110], classified wrong-class vs promo_price); `product_name` TRESEMME box too tall on `169d4a24078a2c9e__card_06` ([2, 8, 209, 126] includes "170ml All Var."); one package `product_image`; `normal_price` 15.600 on `ac4abb0aafd859d0__card_31`; `bundle_badge` "BELI 4 HANYA"; `normal_price` 17.900 on `c87e937cdc241866__card_04`; `promo_badge` "LEBIH HEMAT 25%" on `d88c9373b3cc4bc6__card_06`.
- **Extras 13:** 1 duplicate (`c87e937cdc241866__card_04`: `Beli 2 Harga/pck` vs `Beli2` overlapping boxes), 3 wrong class (normal_price covering a promo_price region on `0b3b5747e27eaf77__card_04`; bundle_badge on the TRESemmé label; normal_price on "EXTRA ISI 35%" discount badge), 9 hallucinated (split product_image fragments, `MANIS&` promo_badge, "ANTI INOD SIGNATURE PERFUME" as bundle_badge, "Mask 30g" as promo_price).
- **Text mismatches 14 of 68:** multi-line/small badges (`2 Lebih Hemat` → `2Lobin` / `2Leih` / `2Lebih`; `BELI 2 GRATIS 1` → `GRATL 1`), threshold-like reads (`HEMAT HINGGA 40%` → `HEMAT 40%`, `HEMAT 40%` → `HEMAT 10%`, `19.900` → `19.000`), a blurry product name (`RINSO ... semua varian` → `RINSO ... ouie rian`), and the overlapping GT `unit_label` box (`... 30g gRP 6.900`).

## Verdict

- **Model kita menang jelas di 16 crop ini** (GT adjudikasi: v2 F1 0.923 vs DeepSeek 0.471 / Muse 0.330; teks end-to-end 54/74 vs 36/74 dan 20/74), termasuk kelas yang VLM paling lemah (discount_badge, unit_label, normal_price). Ini tetap data leaky val-60 — lihat caveat.
- **Post-processing v2 membantu:** pada GT adjudikasi, extra model v1 → v2 turun 13 → 5, duplikat 1 → 0, F1 0.884 → 0.923 tanpa menurunkan recall; pada GT asli F1 0.889 → 0.917. Kebanyakan error tersisa butuh perbaikan model/data (harga berdempetan, box unit_label dua baris, badge multi-baris, OCR badge kecil), bukan sekadar aturan.
- **DeepSeek mengalahkan Muse** (F1 0.471 vs 0.330, mIoU 0.715 vs 0.639, teks 36/74 vs 20/74 end-to-end). Jika VLM dipakai untuk baca teks di crop sulit, DeepSeek satu-satunya kandidat; keduanya belum layak jadi GT latih langsung.
- **Untuk data baru:** pakai prelabel Stage-2 + `needs_review`, lalu review manusia; jangan pakai box VLM langsung. Aturan kelas sudah dikunci di `TAXONOMY.md` (termasuk `product_image` bersih tanpa label lain di dalamnya).
- **Sebelum retrain:** terapkan `TAXONOMY.md` ke label train (unit_label, badge, harga gabung, duplikat) — sudah dilakukan untuk label Stage-2 per 2027-01-01 (1,408 box, audit high=0) — tambah poster/hard examples, lalu jalankan `colab_full_run.py` di Colab untuk retrain + eval pada poster-grouped split. Angka 0.923 bukan skor generalisasi.

## Re-run

Skor awal (gt.json, 3 model):

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --pred ocr_model=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model.json --out hasil\annotation_pilot_score.json
```

Skor adjudikasi + v2:

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt_adjudicated.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --pred ocr_model_v1=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model.json --pred ocr_model_v2=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model_v2.json --out research\layout_ocr\benchmarks\annotation_pilot_v1\score_adjudicated.json
```

Regenerate predictions (short inference on 16 tiny crops; heavier runs belong on Colab):

```powershell
python -X utf8 -m research.layout_ocr.predict_annotations --images research\layout_ocr\data\annotation_pilot_v1\input --weights research\layout_ocr\weights\stage2_best.pt --out research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model_v2.json --imgsz 640 --conf 0.25
```

Use `--iou 0.3` etc. for threshold sensitivity. Scoring is pure Python and lightweight.
