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

RapidOCR `PP-OCRv6_det_small` + `PP-OCRv6_rec_small` on the oracle boxes, no padding/upscale: **30/75 matched (40.0%)**, mean char similarity 0.639, mean token F1 0.569.

| Class | Boxes | Matched | Accuracy | Char sim | Token F1 |
| --- | --- | --- | --- | --- | --- |
| product_name | 16 | 14 | 87.5% | 0.954 | 0.893 |
| unit_label | 2 | 2 | 100.0% | 1.000 | 1.000 |
| discount_badge | 10 | 5 | 50.0% | 0.840 | 0.847 |
| promo_price | 16 | 5 | 31.3% | 0.699 | 0.565 |
| promo_badge | 10 | 2 | 20.0% | 0.538 | 0.480 |
| bundle_badge | 8 | 1 | 12.5% | 0.470 | 0.299 |
| normal_price | 13 | 1 | 7.7% | 0.149 | 0.128 |

Main failure modes: full RapidOCR detector returns empty on many tight boxes (especially strikethrough normal prices), tight price crops split thousands separators (`Rp 26 .500` → `parse_rupiah` reads 26), and cropped badge edges lose tokens.
