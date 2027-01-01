# Layout OCR — Hierarchical 2-Stage YOLO11n + RapidOCR

![Status](https://img.shields.io/badge/status-research%20in%20progress-yellow)
![Tests](https://img.shields.io/badge/tests-161%20passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

Research pipeline for extracting product–price pairs from dense retail promo posters (Alfamart, Alfamidi, Indomaret). A 2-stage detector separates card layout and semantic element roles before OCR, so promo prices are not confused with product names, normal prices, badges, or unit labels.

All components are free and open-source, trainable on **Google Colab (T4 GPU)** or locally on CPU.

## Contents

- [Architecture](#architecture)
- [Package layout](#package-layout)
- [Workflow](#workflow)
  1. [Collect poster pool](#1-collect-poster-pool)
  2. [Import old Stage-1 labels](#2-import-old-stage-1-labels-optional)
  3. [Annotate](#3-annotate)
  4. [Split dataset](#4-split-dataset)
  5. [Train](#5-train)
  6. [Inference](#6-inference)
  7. [Evaluate pairing](#7-evaluate-pairing)
- [Dataset status](#dataset-status)
- [Prelabel heuristics v3](#prelabel-heuristics-v3)
- [Roadmap](#roadmap)
- [License notes](#license-notes)

## Architecture

```
Full poster
   │
   ▼  Stage 1 — YOLO11n (3 classes)
[product_card] [header_banner] [footer_info]
   │
   ├── crop per product_card ──► Stage 2 — YOLO11n (8 classes)
   │                              product_name, product_image, normal_price,
   │                              promo_price, unit_label, discount_badge,
   │                              promo_badge, bundle_badge
   │                                 │
   │                                 ▼  RapidOCR (PP-OCRv6 Small, ONNX)
   │                              OCR on text elements only
   │
   ▼
Output JSON: cards → elements → fields (text per class) → product-price pairs
```

Product–price association comes from **parent card + element class**, not proximity heuristics. `product_image` is skipped by OCR; every text class is OCR'd per element box.

Design rationale: [docs/architecture.md](docs/architecture.md). Model comparison: [docs/model-selection.md](docs/model-selection.md).

## Package layout

| Path | Purpose |
| --- | --- |
| `schema.py` | Stage 1/2 taxonomy, box ↔ YOLO conversion, label I/O, `data.yaml` |
| `dataset.py` | SHA-256 poster pool dedupe, merchant filters, legacy label import, subset selection, deterministic split |
| `pipeline.py` | `analyze_poster`, `parse_rupiah`, `UltralyticsDetector`, `RapidOCRText` |
| `evaluate.py` | Product–price pair extraction and precision/recall/F1 pairing score |
| `pairing_eval.py` | End-to-end pairing evaluator in poster coordinates: pipeline predictions vs pure OCR + proximity baseline, structural GT from grouped-val cards |
| `annotation_bench.py` | Annotation quality benchmark: box P/R/F1 @ IoU, mIoU, confusion, text accuracy |
| `ocr_bench.py` | Oracle-box OCR text benchmark runner/scorer |
| `annotate.py` | OpenCV multi-class annotator (keys 1–8, Enter/N save, right-click delete, `--prelabels`, U undo, C clear, Q quit) |
| `prelabel_elements.py` | RapidOCR + heuristic Stage-2 draft prelabels (v3) |
| `predict_prelabels.py` | Run a trained Stage-2 YOLO model on card crops to write model-draft prelabels |
| `predict_annotations.py` | Run Stage-2 YOLO + per-box OCR on crops → annotation-bench JSON (with confidence, dedupe, filter label non-`product_image` di dalam `product_image`, `needs_review`) |
| `audit_taxonomy.py` | Read-only audit label Stage-2 terhadap `TAXONOMY.md` → `report.json` + `REPORT.md` + overlay high/medium |
| `e2e_eval.py` | End-to-end Stage-1 → Stage-2 → OCR evaluator in poster coordinates (GT built from Stage-1 card boxes + Stage-2 crop labels) |
| `make_release.py` | Build versioned release archives (source, dataset, weights) + manifest (`--stage2-root` to bundle a grouped split) |
| `export_card_crops.py` | Export `product_card` crops from GT labels (`--labels-dir`) or detector (`--weights`) |
| `train_yolo.py` | YOLO training per stage + ONNX export |
| `prepare_dataset.py` | CLI: `pool` / `import-labels` / `subset` / `split` |
| `run_pipeline.py` | CLI: poster → JSON analysis + pairs |
| `colab/train_yolo11n.ipynb` | Google Colab T4 training notebook |
| `colab/colab_full_run.py` | One-shot Colab runner: release download → grouped split → Stage-2 train + eval → OCR benchmark → Drive |
| `colab/colab_eval_only.py` | Eval-only Colab runner (no training): crop mAP for release weights + poster-coordinate end-to-end eval + OCR benchmark |
| `docs/` | Architecture and model-selection notes |
| `tests/` | 161 tests covering schema, dataset, prelabel, annotate, pipeline, evaluate, pairing eval, training, release, OCR benchmark, annotation benchmark, annotation predictor, taxonomy audit, grouped eval, end-to-end eval, Colab runner and eval-only runner |

## Requirements

```bash
python -m pip install -r requirements.txt
python -X utf8 -m pytest research/layout_ocr -q
```

Run all commands below from the repository root. Use whichever Python 3.10+ interpreter is active in your environment (for example `python -X utf8 ...` on Windows with UTF-8 output).

## Workflow

### 1. Collect poster pool

```powershell
python -X utf8 -m research.layout_ocr.prepare_dataset pool --source <legacy-dataset>/data/collected --source <legacy-dataset>/data/posters --source <legacy-dataset>/data/scanharga_posters --source <legacy-dataset>/data/alfamidi_scanharga_2026-11-16 --source <legacy-dataset>/data/alfamidi_scanharga_unannotated --source <legacy-dataset>/data/card_detector/images --merchant alfamart --merchant alfamidi --merchant indomaret --override 0b3b5747e27eaf77=indomaret --override b600c5a3367cc087=alfamart --out research\layout_ocr\data\pool
```

Produces `pool/images/` (hash-named) and `pool/manifest.csv` with a `merchant` column. **Current focus merchants: Alfamart, Alfamidi, Indomaret** (Superindo excluded). Use `--override KEY=MERCHANT` for hash-named files whose merchant is known; duplicates from other sources are detected automatically.

### 2. Import old Stage-1 labels (optional)

```powershell
python -X utf8 -m research.layout_ocr.prepare_dataset import-labels --pool-images research\layout_ocr\data\pool\images --labels-out research\layout_ocr\data\stage1\labels_src --source-images <legacy-dataset>/data/card_detector/images --source-labels <legacy-dataset>/data/card_detector/labels
```

### 3. Annotate

**Stage 1** (3 classes) on full posters:

```powershell
python -X utf8 -m research.layout_ocr.annotate --images research\layout_ocr\data\pool\images --labels research\layout_ocr\data\stage1\labels_src --stage stage1 --only-missing
```

**Stage 2** (8 classes) on card crops:

1. Export crops from **ground-truth Stage-1 labels** (accurate; class `product_card`):

   ```powershell
   python -X utf8 -m research.layout_ocr.export_card_crops --images research\layout_ocr\data\pool\images --labels-dir research\layout_ocr\data\stage1\labels_src --out research\layout_ocr\data\stage2\cards --padding 0.015
   ```

   Detector-based cropping (`--weights ...`) is also supported, but the old baseline `promo_card_yolo11n.pt` over-detects (~58 boxes/poster vs ~20 GT), so only use it after retraining Stage 1.

2. Select a balanced annotation subset (round-robin per poster, drop crops <48 px):

   ```powershell
   python -X utf8 -m research.layout_ocr.prepare_dataset subset --crops-csv research\layout_ocr\data\stage2\cards\crops.csv --crop-images research\layout_ocr\data\stage2\cards\images --out research\layout_ocr\data\stage2\annotate --limit 500 --per-source-limit 15 --min-side 48 --seed 42
   ```

3. Generate automatic prelabels (RapidOCR + heuristics; `product_image` stays manual):

   ```powershell
   python -X utf8 -m research.layout_ocr.prelabel_elements --images research\layout_ocr\data\stage2\annotate\images --out research\layout_ocr\data\stage2\prelabels --workers 4
   ```

4. Review/correct annotations (prelabels are loaded as drafts for crops without labels; right-click a box to delete, then redraw):

   ```powershell
   python -X utf8 -m research.layout_ocr.annotate --images research\layout_ocr\data\stage2\annotate\images --labels research\layout_ocr\data\stage2\labels_src --prelabels research\layout_ocr\data\stage2\prelabels --stage stage2 --only-missing
   ```

### 4. Split dataset

```powershell
python -X utf8 -m research.layout_ocr.prepare_dataset split --images research\layout_ocr\data\pool\images --labels research\layout_ocr\data\stage1\labels_src --out research\layout_ocr\data\stage1 --stage stage1 --val-ratio 0.2 --seed 42
python -X utf8 -m research.layout_ocr.prepare_dataset split --images research\layout_ocr\data\stage2\annotate\images --labels research\layout_ocr\data\stage2\labels_src --out research\layout_ocr\data\stage2 --stage stage2 --val-ratio 0.2 --seed 42
```

### 5. Train

Locally (CPU/GPU):

```powershell
python -X utf8 -m research.layout_ocr.train_yolo --stage stage1 --data research\layout_ocr\data\stage1\data.yaml --base-model yolo11n.pt --epochs 50 --imgsz 1024 --batch 8 --project research\layout_ocr\runs --export-onnx
python -X utf8 -m research.layout_ocr.train_yolo --stage stage2 --data research\layout_ocr\data\stage2\data.yaml --base-model yolo11n.pt --epochs 60 --imgsz 640 --batch 16 --project research\layout_ocr\runs --export-onnx
```

On **Google Colab (T4)**: upload the `research/layout_ocr/data` folder (or a zip) to Google Drive and follow [`colab/train_yolo11n.ipynb`](colab/train_yolo11n.ipynb).

### 6. Inference

```python
from research.layout_ocr import pipeline, evaluate
from research.layout_ocr.run_pipeline import load_bgr

stage1 = pipeline.UltralyticsDetector("runs/yolo11n_stage1/weights/best.pt", "stage1", imgsz=1280)
stage2 = pipeline.UltralyticsDetector("runs/yolo11n_stage2/weights/best.pt", "stage2", imgsz=640)
ocr = pipeline.RapidOCRText()

analysis = pipeline.analyze_poster(
    load_bgr("poster.jpg"), stage1, stage2, ocr,
    min_card_confidence=0.25, min_element_confidence=0.25,
)
pairs = evaluate.extract_pairs(analysis)
print(pairs)
```

CLI:

```powershell
python -X utf8 -m research.layout_ocr.run_pipeline --image poster.jpg --stage1-weights runs\yolo11n_stage1\weights\best.pt --stage2-weights runs\yolo11n_stage2\weights\best.pt --out hasil\poster.json
```

### 7. Evaluate pairing

```powershell
python -X utf8 -m research.layout_ocr.evaluate --pred hasil\pairs_pred.json --gt hasil\pairs_gt.json
```

**Pairing end-to-end di grouped-val (2027-01-01).** `pairing_eval.py` menilai pasangan produk–harga promo di koordinat poster dari 6 poster val grouped (74 crop berlabel, 73 pasangan GT struktural = satu per crop berlabel yang punya `product_name` dan `promo_price`; satu crop tanpa `promo_price` dikecualikan). GT tidak punya teks, jadi kecocokan dinilai secara geometris: box produk hasil prediksi harus cocok dengan box `product_name` GT dan box harga dengan salah satu box `promo_price` GT; cocok jika IoU >= 0.5 **atau** box prediksi berada di dalam box GT (pusat di dalam, luas prediksi <= luas GT) agar box baris OCR tetap bisa cocok dengan GT nama produk multi-baris. Pencocokan satu-ke-satu greedy per poster. Prediksi pipeline dari kartu yang tidak cocok dengan crop berlabel diabaikan dan dihitung di `ignored_pred_pairs`; baseline OCR penuh di-scope dengan pusat box harga di dalam kartu berlabel. Baseline murni OCR + proksimitas: RapidOCR pada poster penuh, deteksi baris harga heuristik (Rp/ribuan, buang `%`, satuan, kata badge), pasangkan tiap harga dengan baris teks non-harga terdekat (bisa di atas atau di bawah, jarak maksimum 0.3 x sisi terpanjang poster).

```powershell
python -X utf8 -m research.layout_ocr.pairing_eval --pred research\layout_ocr\hasil\colab_v0_4_3_val_gap\metrics\predictions_v0.4.2.json --stage1-root research\layout_ocr\data\stage1 --stage2-dir research\layout_ocr\data\stage2_grouped --out research\layout_ocr\hasil\colab_v0_4_3_val_gap\metrics\pairing_v0.4.2.json
python -X utf8 -m research.layout_ocr.pairing_eval --baseline --stage1-root research\layout_ocr\data\stage1 --stage2-dir research\layout_ocr\data\stage2_grouped --out research\layout_ocr\hasil\colab_v0_4_3_val_gap\metrics\pairing_baseline.json
```

| Metode | GT pair | Pred pair | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline OCR penuh + proksimitas | 73 | 120 | 30 | 90 | 43 | 0.250 | 0.411 | **0.311** |
| Pipeline v0.4.1 (56 pair in-scope; 66 ignored) | 73 | 56 | 56 | 0 | 17 | 1.000 | 0.767 | **0.868** |
| Pipeline v0.4.2 (50 pair in-scope; 52 ignored) | 73 | 50 | 49 | 1 | 24 | 0.980 | 0.671 | **0.797** |

Rincian jujur: (1) baseline mencocokkan box harga untuk 53/73 pasangan GT, tetapi hanya 30/73 yang juga dapat produk benar; F1 antar-poster sangat bervariasi (85ae 0.536, bc27 0.788, a354 0.033, 6652 dan b600 0.000) karena pemilihan teks terdekat salah mengambil badge/fine print dan harga coret ikut terbaca sebagai harga promo. (2) Recall pipeline dibatasi recall kartu Stage-1 dan elemen/parse Stage-2: hanya 58 dari 74 crop berlabel yang punya kartu prediksi cocok; v0.4.1 mengekstrak pasangan untuk 56 kartu, v0.4.2 untuk 50 kartu (satu FP v0.4.2 berharga 201 dari OCR terpotong). (3) Metrik ini struktural per kartu (bukan per instance harga jika satu kartu punya beberapa `promo_price`), memakai satu split 6 poster, dan bukan evaluasi generalisasi eksternal. Artefak: `hasil/colab_v0_4_3_val_gap/metrics/pairing_v0.4.1.json`, `pairing_v0.4.2.json`, `pairing_baseline.json`, dan `ocr/pairing_baseline_ocr.json` (baris OCR + pasangan baseline; OCR lokal CPU ~62 detik untuk 6 poster).

### 8. Evaluate honestly (grouped-by-poster + OCR text benchmark)

**Grouped-by-poster split.** Cek kebocoran poster antara train dan val, lalu bikin split yang mengelompokkan semua crop dari poster yang sama ke satu split:

```powershell
python -X utf8 -m research.layout_ocr.group_eval check --data-root research\layout_ocr\data\stage2
python -X utf8 -m research.layout_ocr.group_eval split --data-root research\layout_ocr\data\stage2 --out research\layout_ocr\data\stage2_grouped --val-ratio 0.2 --seed 42 --force
```

**End-to-end evaluation (poster coordinates).** `e2e_eval.py` menjalankan Stage-1 pada poster val, Stage-2 pada tiap crop kartu yang terdeteksi, lalu memetakan box Stage-2 kembali ke koordinat poster (`card_box[0]+x1, card_box[1]+y1, card_box[0]+x2, card_box[1]+y2`) dan OCR pada elemen teks. GT poster dibangun dari box `product_card` Stage-1 GT + ROI crop ber-padding (sama dengan `export_card_crops`, 0.015) + label Stage-2. Skor per kelas untuk Stage-1 dan Stage-2: F1, mIoU, duplikat, salah kelas, halusinasi, matched/missed/extra; ditambah akurasi teks per kelas. **Caveat metodologi:** (1) skor Stage-2 end-to-end hanya menghitung prediksi dari kartu yang cocok (IoU >= 0.5) dengan crop val berlabel, karena GT hanya mencakup 74 crop val terpilih sedangkan poster val memuat banyak kartu lain yang belum dianotasi; (2) tidak ada GT teks untuk poster val grouped — semua 16 crop `ocr_text_v1` jatuh di grouped train — sehingga akurasi teks end-to-end val saat ini **N/A**; (3) crop mAP grouped-val memakai `data.yaml` dengan root absolut yang ditulis ulang runner, bukan path relatif bawaan zip dataset.

**OCR text benchmark** (oracle box: OCR hanya dijalankan pada box ground-truth, jadi mengukur akurasi teks tanpa noise deteksi). Ground truth ada di `benchmarks/ocr_text_v1.json`:

```powershell
python -X utf8 -m research.layout_ocr.ocr_bench predict --gt research\layout_ocr\benchmarks\ocr_text_v1.json --images-dir research\layout_ocr\data\stage2\images\val --out hasil\ocr_pred_v1.json
python -X utf8 -m research.layout_ocr.ocr_bench score --gt research\layout_ocr\benchmarks\ocr_text_v1.json --pred hasil\ocr_pred_v1.json --out hasil\ocr_score_v1.json
```

Aturan skor: harga cocok jika nilai integer hasil `parse_rupiah` sama; `product_name` cocok jika similaritas teks ternormalisasi >= 0.85 atau token F1 >= 0.8; badge/unit_label cocok jika teks ternormalisasi sama persis. Output berisi akurasi per kelas, rata-rata similaritas karakter, token F1, parse rate harga, dan daftar mismatch.

Baseline v1 (2026-12-30, RapidOCR `PP-OCRv6_det_small` + `PP-OCRv6_rec_small`, oracle box tanpa padding): **30/75 cocok (40.0%)** dengan scorer awal. Setelah perbaikan pipeline (lihat di bawah): **64/75 cocok (85.3%)**, rata-rata similaritas karakter 0.924, token F1 0.881. Prediksi baseline lama jika di-rescore dengan normalisasi token baru = 33/75 (44.0%).

| Kelas | Box | Cocok | Akurasi | Char sim | Token F1 | Catatan |
| --- | --- | --- | --- | --- | --- | --- |
| product_name | 16 | 15 | 93.8% | 0.962 | 0.909 | 1 nama blur |
| unit_label | 2 | 2 | 100.0% | 1.000 | 1.000 | sampel sangat sedikit |
| discount_badge | 10 | 7 | 70.0% | 0.926 | 0.927 | badge kecil multi-baris masih terpotong |
| promo_price | 16 | 16 | 100.0% | 0.869 | 0.835 | parse rate 100% |
| promo_badge | 10 | 8 | 80.0% | 0.991 | 0.900 | `MEMBER HEMA` terpotong di tepi box |
| bundle_badge | 8 | 4 | 50.0% | 0.806 | 0.742 | badge sangat kecil / teks terpotong |
| normal_price | 13 | 12 | 92.3% | 0.950 | 0.921 | 1 harga coret salah baca (19.900 → 19.000) |
| **Total** | **75** | **64** | **85.3%** | **0.924** | **0.881** | |

Perbaikan yang diukur (2026-12-30):
- `RapidOCRText` sadar kelas: harga dicoba rec-only dulu (detektor penuh sering kosong di box ketat), `product_name`/`unit_label`/`discount_badge` pakai deteksi penuh, badge `promo_badge`/`bundle_badge` rec-only lalu fallback ke full layout jika hanya 1 token; ada fallback silang rec-only ↔ full.
- Fragmen teks diurutkan posisi (atas→bawah, kiri→kanan) memakai kotak RapidOCR.
- `parse_rupiah` tahan noise OCR: spasi di dalam angka (`Rp 26 .500`), salah baca O/l/S/I sebagai digit, dan digit ekstra di grup ribuan (`Rp 21.9 006` → 21900).
- Scorer memecah batas huruf–angka (`2Pcs` = `2 Pcs`, `EXTRA35%` = `EXTRA 35%`).

Sisa error: badge multi-baris kecil (`2 Lebih Hemat`, `BELI 2 GRATIS 1`), teks badge terpotong di tepi box ground truth, dan harga coret tipis. Padding/upscale bisa membantu sebagian box tapi juga menarik teks tetangga (uji awal: pad 0.08 tidak konsisten), jadi belum dijadikan default.

**Annotation quality benchmark** (box + class + teks untuk anotator from-scratch). Ground truth pilot: `benchmarks/annotation_pilot_v1/gt.json` (16 crop, 92 box silver reference, 1 box salah label dikeluarkan) dan `gt_adjudicated.json` versi `1.2-adjudicated` (93 box / 74 berteks setelah adjudikasi visual 2026-12-31 + revisi aturan ketat 2027-01-01; aturan di `TAXONOMY.md`). `gt.json` tidak diubah.

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt_adjudicated.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --pred ocr_model_v1=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model.json --pred ocr_model_v2=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_ocr_model_v2.json --out research\layout_ocr\benchmarks\annotation_pilot_v1\score_adjudicated.json
```

Metrik: P/R/F1 @ IoU 0.5 (greedy one-to-one per crop/kelas), mean IoU, confusion matrix, error box (`duplicate`, `wrong_class`, `hallucinated`, `missed`), dan akurasi teks memakai aturan `ocr_bench` hanya untuk box yang cocok. Opsi `--iou` untuk uji sensitivitas. Hasil awal vs `gt.json`: Muse F1 0.322 / mIoU 0.635 / teks 20 dari 22 box cocok; DeepSeek 0.445 / 0.713 / 36 dari 39; model kita v1 0.889 / 0.867 / 54 dari 68 (54/75 GT teks end-to-end). Setelah adjudikasi GT + revisi aturan ketat + post-processing v2 (`predict_annotations.py`: dedupe box sekelas, buang semua label non-`product_image` di dalam `product_image` (containment >= 0.8), flag `needs_review`): Muse **0.330** / 0.639 / 20/22; DeepSeek **0.471** / 0.715 / 36/39; model v1 **0.884**; model v2 **0.923** / mIoU 0.859 / teks 54 dari 66 (54/74 GT teks end-to-end). Pada `gt.json` asli v2 = F1 0.917 / mIoU 0.863 / teks 53/75. Extra v2 pada GT adjudikasi = 5 (0 duplikat, 2 salah kelas, 3 halusinasi), missed 9, dan 14/89 prediksi ditandai `needs_review`. Catatan jujur: 16 crop ini dari val-60 yang posternya bocor ke train dan sudah dilihat model kita, jadi 0.923 bukan skor generalisasi; GT adjudikasi juga masih silver. Detail + per-kelas di `benchmarks/annotation_pilot_v1/README.md`.

**Audit label read-only** (`audit_taxonomy.py`, murni geometri, tanpa OCR/inference/training). Memeriksa label Stage-2 terhadap `TAXONOMY.md` dan menulis laporan ke folder gitignored:

```powershell
python -X utf8 -m research.layout_ocr.audit_taxonomy --labels-dir research\layout_ocr\data\stage2\labels_src --manifest research\layout_ocr\data\stage2\annotate\selected.csv --images-dir research\layout_ocr\data\stage2\annotate\images --out hasil\taxonomy_audit
```

Hasil awal (2026-12-31, 305 file / 1,429 box): high = 11 `unit_label_price_overlap` di 7 crop (`169d...card_05..08`, `3d41...card_02`, `4ccd...card_05`, `ebde...card_03`); medium = 17 `badge_in_product_image`, 20 `price_too_tall`, 8 `unit_label_overlap_name`, 4 `unit_label_oversized`; review = 11 `missing_product_image`, 5 file kosong di luar manifest (`crop_no_labels` + `label_not_in_manifest`). Tindak lanjut high (2026-12-31): 7 file `labels_src` diperbaiki (backup di `labels_src_backup_pre_highfix`, salinan `labels/train|val` disinkronkan) - pisah/rapikan box `unit_label` vs harga, pecah `product_name`/`unit_label` di 169d, hapus `unit_label` yang menimpa harga. Tindak lanjut medium badge (2026-12-31): 9 label non-promo packaging yang salah dihapus (`169d...card_13`, `3e3a...card_03`, `3e3a...card_07`, `85ae...card_16`, `9d0f...card_19`, `a354...card_10`, `ac4a...card_17`, `d88c...card_04`, `ebde...card_03`) + 2 `promo_badge` → `discount_badge` (`c87e...card_15`, `d88c...card_06`), backup `labels_src_backup_pre_mediumfix`, split disinkronkan. Audit ulang: 305 file / 1,419 box, **high = 0**; medium = 8 `badge_in_product_image` (badge promo tercetak/overlap), 21 `price_too_tall`, 8 `unit_label_overlap_name`, 2 `unit_label_oversized`; review tetap 11 + 5.

Tindak lanjut aturan ketat `product_image` bersih (2027-01-01): `TAXONOMY.md` diperketat — semua teks/klaim yang tercetak di kemasan (termasuk `LEBIH HEMAT 25%`, `EXTRA ISI 35%`, `BELI 3 GRATIS 1`) adalah bagian `product_image`, bukan badge; badge hanya materi promo retail eksternal; `product_image` tidak boleh memuat box label lain. `audit_taxonomy.py` menambah aturan `label_in_product_image` (medium) + allowlist `DEFAULT_ALLOWED_IMAGE_OVERLAPS` (pengecualian diagonal terdokumentasi: `c87e...card_09` `promo_badge`); `predict_annotations.py` membuang semua label non-`product_image` yang berada di dalam prediksi `product_image` (containment >= 0.8). Pembersihan label (backup `labels_src_backup_pre_clean_product_image` lalu `labels_src_backup_pre_nested_cleanup`, split disinkronkan): 6 badge promo tercetak dihapus, `a354...card_23` `product_image` dipecah dua (badge eksternal `HEMAT 20%` dipertahankan), 11 `product_image` dikecilkan, 7 `product_image` palsu/duplikat dihapus (4 crop tanpa produk terlihat kini masuk `missing_product_image`). Audit ulang final: 305 file / **1,407 box** (product_name 306, product_image 308, normal_price 270, promo_price 326, unit_label 19, discount_badge 49, promo_badge 101, bundle_badge 28), **high = 0**; medium = 31 (21 `price_too_tall`, 8 `unit_label_overlap_name`, 2 `unit_label_oversized`); review = 25 (15 `missing_product_image`, 5 `crop_no_labels`, 5 `label_not_in_manifest`); `label_in_product_image` = 0, `badge_in_product_image` = 0.

Review per-crop `unit_label` (2027-01-01, backup `labels_src_backup_pre_unit_label_fix`, split disinkronkan): 9 crop diperbaiki — `169d...card_05` dua baris varian+ukuran jadi `product_name`; `169d...card_08` blok unit 4 baris dipecah jadi 3 `unit_label` + 2 `product_name` (`Wings`, `Sirih 35cm`); `2b2b...card_04` dan `2b2b...card_06` `unit_label` dihapus karena ukuran menempel di baris nama; `169d...card_09`, `169d...card_12`, `2b2b...card_02`, `8523...card_07`, dan `91b8...card_01` `product_name` dikecilkan agar tidak menelan `unit_label`/`300g`/`225ml tpk`/`H&MTH 20s` (di `91b8...card_01` `unit_label` `Salada 40g` dihapus karena menyatu dengan baris nama). Audit final: 305 file / **1,408 box** (product_name 310, product_image 308, normal_price 270, promo_price 326, unit_label 16, discount_badge 49, promo_badge 101, bundle_badge 28), **high = 0**; medium = 21 (semua `price_too_tall`); review = 25 (15 `missing_product_image`, 5 `crop_no_labels`, 5 `label_not_in_manifest`); `unit_label_overlap_name` = 0, `unit_label_oversized` = 0, `label_in_product_image` = 0, `badge_in_product_image` = 0. Overlay + laporan di `hasil/taxonomy_audit/`.

Review `price_too_tall` (2027-01-01, backup `labels_src_backup_pre_price_tall_fix`, split disinkronkan): 17 box `promo_price` dirapatkan ke teks harga saja (sebelumnya menelan harga coret `normal_price` di kanan atas dan/atau `product_name` di bawah; 3 `product_name` di `1689f...card_34`, `9d0f...card_06`, `9d0f...card_12` ikut dirapikan tepi atasnya). 4 kandidat `normal_price` di `edae...card_02/03/06/08` dipertahankan — box sudah pas membingkai satu baris harga besar, hanya false positive rasio. Audit final: 305 file / **1,408 box** (komposisi kelas tetap), **high = 0**; medium = 4 (semua `normal_price` `price_too_tall` valid); review = 25; `unit_label_overlap_name` = 0, `unit_label_oversized` = 0, `label_in_product_image` = 0, `badge_in_product_image` = 0.

Tambah 10 hard examples (2027-01-01, backup `labels_src_backup_pre_hard_examples`, split + grouped disinkronkan): `119a...card_21`, `1689...card_26`, `82aa...card_01`, `82aa...card_26`, `ac4a...card_24`, `ac4a...card_28` (`BELI 2 HANYA`), `aeac...card_02`, `aeac...card_06`, `9d0f...card_20`, `fcb2...card_19` — mencakup badge multi-baris, harga `15.600`/`19.200`/`16.900`, badge bundle, dua `product_image` bersih/terpisah, dan kemasan kedua terpotong. `data/stage2_grouped` dibangun ulang dengan 6 poster val eksplisit (251 train / 59 val, 0 overlap; 10 hard example masuk train) dan dataset lokal `v0.4.2` dibuat untuk input Colab (belum dirilis/push). Audit final: 315 file / **1,464 box** (product_name 320, product_image 327, normal_price 278, promo_price 336, unit_label 16, discount_badge 54, promo_badge 103, bundle_badge 30), **high = 0**; medium = 4 (`normal_price` valid di 4 crop `edae...`); review = 25 (15 `missing_product_image`, 5 `crop_no_labels`, 5 `label_not_in_manifest`); `unit_label_overlap_name` = 0, `unit_label_oversized` = 0, `label_in_product_image` = 0, `badge_in_product_image` = 0. Test total **132 passed**.

### 9. Colab sekali jalan (laptop tetap ringan)

Jalankan satu cell di Google Colab (T4), bukan di laptop:

```python
!git clone https://github.com/xinrilie/promo-poster-ocr.git
%cd promo-poster-ocr
!python research/layout_ocr/colab/colab_full_run.py --epochs 80 --imgsz 640 --batch 16
```

Script ini otomatis: mount Google Drive, install dependency jika belum ada, download + verifikasi SHA-256 dataset & weights release `v0.4.2` (default; pakai `--release v0.4.1` untuk baseline lama), cek kebocoran split, recreate grouped split (`val_ratio=0.2`, `seed=42`), evaluasi Stage-2 rilis pada grouped val, train Stage-2 di grouped split, evaluasi model baru, lalu jalankan OCR text benchmark. Semua artefak kecil (reports, metrics, `stage2_grouped_best.pt`, skor OCR, `colab_summary.json`) disimpan di `/content/drive/MyDrive/promo_poster_ocr_colab`; checkpoint training ada di subfolder `runs/`.

Opsi: `--export-onnx`, `--skip-ocr`, `--out-dir`, `--work-dir`, `--seed`, `--val-ratio`, `--dataset-zip`, `--weights-zip`, `--val-posters`. Override `--dataset-zip`/`--weights-zip` memakai zip lokal/Drive tanpa fetch aset itu dari GitHub; `--val-posters` mengunci poster val agar split grouped tetap sebanding saat crop baru ditambah. Di laptop cukup edit kode + `pytest`; jangan jalankan training/evaluasi YOLO atau sweep OCR lokal.

Hasil run Colab T4 (2027-01-01, dataset `v0.4.2` dari Drive My Drive root, weights `v0.4.1` release, `--val-posters 3d419164273f0344,6652b695f1f4c95d,85aeae89ffef3493,a3549cd37ebcbc9d,b600c5a3367cc087,bc27533b02311bc6 --epochs 80`): grouped split 310 item → **251 train / 59 val**, 0 overlap (23/6 poster). Baseline weights `v0.4.1` pada grouped val: mAP@0.5 **0.943** / mAP@50-95 **0.711** (P 0.923 / R 0.883) — angka ini **bocor** karena 6 poster val menyumbang 52 crop di train lama. Stage-2 grouped retrain 80 epoch (best epoch 62, ~0.115 jam T4): **mAP@0.5 0.808 / mAP@50-95 0.589**, P 0.871 / R 0.772 — angka held-out per poster pertama yang jujur. AP50-95 per kelas: product_name 0.753, product_image 0.607, normal_price 0.692, promo_price 0.554, discount_badge 0.622, promo_badge 0.308; AP50 discount_badge 0.795, promo_badge 0.395. `unit_label` dan `bundle_badge` 0 instance di val (metrik per-class lama fallback ke mAP overall; runner sudah diperbaiki agar kelas absen = null). OCR benchmark oracle-box di T4: **64/75 (85.3%)**, char sim 0.924, token F1 0.881. Artefak di Drive `promo_poster_ocr_colab/{colab_summary.json,metrics,reports,ocr,weights/stage2_grouped_best.pt,runs/stage2_grouped}` + salinan lokal `hasil/colab_v0_4_2_grouped/` dan `releases/promo_poster_ocr_v0.4.2_grouped_stage2_best.pt`; dataset/code `v0.4.2` zip ada di Drive My Drive root dan sudah dirilis di GitHub release `v0.4.2`. Catatan: `colab_summary.json` run ini masih memakai parser per-kelas lama (baris `ap50` tergeser untuk kelas yang tidak ada di val); `per_class_metrics` di runner sudah diperbaiki dengan test, dan angka AP50 terkoreksi di atas yang dipakai.

**Eval-only val gap v0.4.3 (2027-01-01, Colab T4).** `colab_eval_only.py` tanpa training pada dataset kandidat `v0.4.3` (325 crop; grouped **251 train / 74 val**, 0 overlap; 74 crop val / 322 box) membandingkan weights rilis v0.4.1 dan v0.4.2. Crop mAP grouped-val 74 crop: v0.4.1 **0.7897 mAP@0.5 / 0.5804 mAP@50-95** (P 0.819 / R 0.777); v0.4.2 **0.7922 / 0.5669** (P 0.784 / R 0.798). AP50 per kelas v0.4.1 vs v0.4.2: product_name 0.987 vs 0.939, product_image 0.756 vs 0.848, normal_price 0.970 vs 0.922, promo_price 0.978 vs 0.913, discount_badge 0.672 vs 0.784, promo_badge 0.912 vs 0.396, bundle_badge 0.253 vs 0.745; `unit_label` null/0 instance di val (N/A). End-to-end poster (6 poster, 74 crop berlabel, 322 elemen GT; 58 kartu prediksi cocok dengan crop berlabel): Stage-1 GT 149 / pred 132, TP 114 / FP 18 / FN 35 → P 0.864 / R 0.765 / F1 0.811, mIoU 0.872 (identik untuk kedua weights). Stage-2 v0.4.1: TP 226 / FP 28 / FN 96 → P 0.890 / R 0.702 / F1 0.785, mIoU 0.890 (1 duplikat, 4 salah kelas, 23 halusinasi); v0.4.2: TP 215 / FP 29 / FN 107 → P 0.881 / R 0.668 / F1 0.760, mIoU 0.863 (0 duplikat, 3 salah kelas, 26 halusinasi). F1 end-to-end per kelas v0.4.1 vs v0.4.2: product_name 0.851 vs 0.849, product_image 0.643 vs 0.671, normal_price 0.850 vs 0.826, promo_price 0.833 vs 0.766, discount_badge 0.889 vs 0.778, promo_badge 0.667 vs 0.250, bundle_badge 0.400 vs 1.000; `unit_label` 1 prediksi (FP) di v0.4.1 dan 0 di v0.4.2. Akurasi teks end-to-end val **N/A** (0 GT teks; semua crop GT OCR benchmark jatuh di grouped train), OCR benchmark oracle-box tetap **64/75 (85.3%)**. Artefak: `hasil/colab_v0_4_3_val_gap/` + Drive `promo_poster_ocr_colab/val_gap_v0_4_3`; split 251/74 sesuai dataset kandidat, weights tidak berubah dari v0.4.2.

## Dataset status

Focus merchants (Superindo excluded):

- `data/pool/`: **29 unique posters** — 13 Indomaret, 15 Alfamidi, 1 Alfamart (SHA-256 dedupe).
- `data/stage1/`: **29 labeled posters** (568 `product_card` boxes imported by hash from old labels), split **23 train / 6 val**.
- `data/stage2/cards/`: **568 card crops** exported from Stage-1 GT labels (`--labels-dir`).
- `data/stage2/annotate/`: **325 selected crops** (29 posters: 310 v0.4.2 + 15 val-gap crops) for 8-class annotation.
- `data/stage2/labels_src/`: **325 annotated selected crops** (330 label files incl. 5 empty/outside-manifest) — **1,535 boxes** (product_name 335, product_image 348, normal_price 292, promo_price 352, unit_label 16, discount_badge 57, promo_badge 103, bundle_badge 32). Raw `data/stage2` split is 250 train / 75 val (legacy val still poster-leaky); authoritative `data/stage2_grouped` split is **251 train / 74 val** (23 / 6 posters, 0 overlap). 21 label files were refined in v0.4.0; high-overlap, badge, strict clean-`product_image`, per-crop `unit_label`, `price_too_tall`, and 10 hard-example additions applied 2026-12-31 to 2027-01-01 (backups under `labels_src_backup_pre_*`, split copies synced).
- **Split leakage (found 2026-12-30):** all 60 val crops come from 25 posters that also appear in train (leak fraction 100%; train has 29 posters, val 25). The existing val-60 is an in-poster sanity check, not a generalization benchmark. A grouped-by-poster split (`data/stage2_grouped/`, 251 train / 74 val crops from 23 / 6 posters, 0 overlap; 10 hard examples in train, val posters unchanged) can be built with `group_eval split --val-posters ...`. A grouped-retrained Stage-2 model from Colab T4 scored **80.8% mAP@0.5 / 58.9% mAP@50-95** on the old 59-crop grouped val (vs 94.3% / 71.1% for the leaky v0.4.1 weights on the same split); v0.4.3 closes the val gap with 15 extra val crops (val 59 → 74, train 251 unchanged) and re-evaluates both weights; see section 9.
- `benchmarks/ocr_text_v1.json`: oracle-box OCR text benchmark, 16 rare-class crops / 75 text boxes (selected from the old raw val-60; under poster-grouped split all 16 sit in **train**, so it measures RapidOCR copy accuracy only, not held-out grouped-val generalization; the 6 grouped-val posters have no text GT and grouped-val end-to-end text accuracy is N/A). One mislabeled packaging-as-badge box skipped.
- `benchmarks/annotation_pilot_v1/`: annotation pilot on the same 16 crops - `gt.json` (92 box / 75 berteks silver), `gt_adjudicated.json` (93 box / 74 berteks, v1.2-adjudicated), `TAXONOMY.md`, prompt, Muse/DeepSeek/our-model v1+v2 predictions, scores. Model kita v2 F1 **0.923** pada GT adjudikasi (0.917 pada GT asli; leaky val, bukan generalisasi), DeepSeek 0.471, Muse 0.330 @ IoU 0.5; belum gold-standard GT.
- `data/stage2/prelabels/`: **1,194 draft boxes v3** for 300 crops — product_name 298, normal_price 271, promo_price 330, unit_label 110, discount_badge 57, promo_badge 107, bundle_badge 21, product_image 0 (manual).
- `data/stage2/prelabels_model/`, `data/stage2/prelabels_hybrid/`, `data/stage2/prelabels_final/`: model-draft, hybrid, and final-model drafts for all 300 crops.

Data (`data/`), weights (`*.pt`/`*.onnx`), and `runs/` are not committed (see `.gitignore`).

## Releases

Versioned releases bundle source code, dataset, and (when present in `research/layout_ocr/weights/`) trained weights, plus a manifest with SHA-256 checksums:

```powershell
python -X utf8 -m research.layout_ocr.make_release --version v0.2.0
gh release create v0.2.0 research\layout_ocr\releases\promo_poster_ocr_v0.2.0_* --title "v0.2.0" --notes "..."
```

Release archives are written to `research/layout_ocr/releases/` (ignored by git).

Latest published release: **v0.4.2** - 310-crop dataset (1,464 boxes incl. 10 hard examples) + grouped T4 Stage-2 weight (`stage2_best.pt`: `80.8%` mAP@0.5 / `58.9%` mAP@50-95 on 59 honest grouped-val crops; `stage1_best.pt` unchanged) + source. v0.4.1 (300-crop dataset + v0.3.0 weights, refined val-60 `92.5%` / `70.2%` leaky) and v0.4.0 remain available. **v0.4.3 candidate (local, unpublished/uncommitted):** 325-crop dataset (1,535 boxes), grouped split 251 train / 74 val, weights unchanged from v0.4.2; manifest marked `candidate_unpublished`.

## Prelabel heuristics v3

`prelabel_elements.py` turns RapidOCR line boxes into draft Stage-2 boxes:

- price fragment merge (`Li22.` + `.700` → merged price box)
- badge phrase merge (`Beli2` + `Gratis` + `1`, split `Lebih` + `Hemat`)
- contextual 3-digit top-right price (`380`)
- top-left `product_name` picker over bottom packaging/fine print
- ignore fine print (`keterangan lebih lanjut`, `hubungi`, `promo yang bertanda`)
- nested `unit_label` inside `product_name` (newer annotation convention)

Evaluated on 90 annotated crops (IoU-style class coverage tolerance 0.4):

| Version | Miss | Extra | Notes |
| --- | --- | --- | --- |
| v2 baseline | 32 | 50 | tuned on first 52 crops |
| v3 (current) | **11** | **31** | new-38 subset: miss 6 / extra 8 |

v3 has 19 regression tests in `tests/test_layout_prelabel.py`. Most remaining extras are nested `unit_label` boxes in older annotations and ambiguous badge phrases such as "2 Lebih Hemat" (labeled as promo badge in some cards, bundle badge in others).

## Roadmap

- [x] Review all 300 Stage-2 crops in `annotate.py` (1,408 boxes after strict clean-`product_image` cleanup + per-crop `unit_label` review).
- [x] Train preliminary Stage-1 and Stage-2 YOLO11n on Colab T4 and export ONNX.
- [x] Retrain final Stage-2 on the full 300-crop dataset (240 train / 60 val): v0.3.0 weights score 92.5% / 70.2% on refined val-60 (90.1% / 68.6% on old labels); v0.4.0 retrain (88.3% / 66.5%) regressed on `unit_label`, so v0.4.1 keeps the v0.3.0 weights.
- [ ] Enrich dataset with more Alfamart posters (currently only 1 source poster).
- [x] Measure per-class mAP@0.5 on grouped val and end-to-end product–price pairing F1 (pipeline vs proximity baseline; section 7).
- [x] Add grouped-by-poster split/leakage tooling and OCR text benchmark v1 (oracle boxes, 75 boxes).
- [ ] Retrain Stage-2 on the poster-grouped split (Colab) and report grouped per-class metrics + OCR text baseline.
- [x] Compare against plain OCR + proximity baseline (pairing F1 0.868/0.797 vs 0.311; section 7).
- [ ] Compare against flat 1-stage detector.
- [x] Release annotated Stage-2 dataset through GitHub Releases (v0.2.0).

## Training results (2026-12-30)

| Model | Train labels | Val labels | Epochs | mAP@0.5 | mAP@50-95 |
| --- | --- | --- | --- | --- | --- |
| Stage 1 YOLO11n | 23 train / 6 val posters | Stage-1 val | 60 | 95.0% | — |
| Stage 2 YOLO11n (preliminary) | 72 train / 18 val crops | old | 80 | 69.6% | 46.8% |
| Stage 2 YOLO11n (v0.3.0 weights) | 240 old-label crops | old | 80 | 90.1% | 68.6% |
| Stage 2 YOLO11n (v0.3.0 weights, shipped in v0.4.1) | 240 old-label crops | refined | 80 | **92.5%** | **70.2%** |
| Stage 2 YOLO11n (v0.4.0 retrain, superseded) | 240 refined crops | refined | 80 (early stop 64, best 39) | 88.3% | 66.5% |

Apple-to-apple on refined val-60 (60 crops, 287 instances, local CPU re-validation unless noted):

- v0.3.0 weights: P 87.2%, R 91.1%, mAP@0.5 **92.5%**, mAP@50-95 **70.2%**.
- v0.4.0 retrained weights: Colab T4 P 90.9%, R 83.1%, mAP@0.5 88.6%, mAP@50-95 66.6%; local CPU P 91.1%, R 82.3%, mAP@0.5 88.3%, mAP@50-95 66.5%.
- Excluding `unit_label`, the v0.4.0 retrain is slightly better: mAP@0.5 92.5% vs 91.5%, mAP@50-95 69.3% vs 68.5%. The aggregate drop is isolated to `unit_label` (only 2 val boxes in 1 image; AP50 0.595 vs 0.995). Two extra retrains (seed 0, `unit_label` oversampling x3) did not recover it (AP50 0.284 and 0.663). v0.4.1 therefore ships the refined dataset with the v0.3.0 Stage-2 weights.

Stage-2 coverage on val 60 (v0.3.0, old labels, class match, box coverage >= 0.4): model-only miss=22 / extra=28; hybrid heuristic-text + model image/unit miss=11 / extra=10.

## Target metrics

| Metric | Target |
| --- | --- |
| Stage 1 mAP@0.5 | > 90% |
| Stage 2 mAP@0.5 | > 85% |
| Product–price pairing | > 90% F1 |

## License notes

- **Ultralytics YOLO11n**: AGPL-3.0 — fine for research; commercial deployment requires an Ultralytics license or a different model.
- **RapidOCR / PP-OCRv6 Small**: Apache-2.0.
- Repository code: MIT (see root `LICENSE`).
