# Layout OCR — Hierarchical 2-Stage YOLO11n + RapidOCR

![Status](https://img.shields.io/badge/status-research%20in%20progress-yellow)
![Tests](https://img.shields.io/badge/tests-100%20passing-brightgreen)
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
| `annotation_bench.py` | Annotation quality benchmark: box P/R/F1 @ IoU, mIoU, confusion, text accuracy |
| `ocr_bench.py` | Oracle-box OCR text benchmark runner/scorer |
| `annotate.py` | OpenCV multi-class annotator (keys 1–8, Enter/N save, right-click delete, `--prelabels`, U undo, C clear, Q quit) |
| `prelabel_elements.py` | RapidOCR + heuristic Stage-2 draft prelabels (v3) |
| `predict_prelabels.py` | Run a trained Stage-2 YOLO model on card crops to write model-draft prelabels |
| `predict_annotations.py` | Run Stage-2 YOLO + per-box OCR on crops → annotation-bench JSON (with confidence) |
| `make_release.py` | Build versioned release archives (source, dataset, weights) + manifest |
| `export_card_crops.py` | Export `product_card` crops from GT labels (`--labels-dir`) or detector (`--weights`) |
| `train_yolo.py` | YOLO training per stage + ONNX export |
| `prepare_dataset.py` | CLI: `pool` / `import-labels` / `subset` / `split` |
| `run_pipeline.py` | CLI: poster → JSON analysis + pairs |
| `colab/train_yolo11n.ipynb` | Google Colab T4 training notebook |
| `colab/colab_full_run.py` | One-shot Colab runner: release download → grouped split → Stage-2 train + eval → OCR benchmark → Drive |
| `docs/` | Architecture and model-selection notes |
| `tests/` | 109 tests covering schema, dataset, prelabel, annotate, pipeline, evaluate, training, release, OCR benchmark, annotation benchmark, annotation predictor, grouped eval, Colab runner |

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

### 8. Evaluate honestly (grouped-by-poster + OCR text benchmark)

**Grouped-by-poster split.** Cek kebocoran poster antara train dan val, lalu bikin split yang mengelompokkan semua crop dari poster yang sama ke satu split:

```powershell
python -X utf8 -m research.layout_ocr.group_eval check --data-root research\layout_ocr\data\stage2
python -X utf8 -m research.layout_ocr.group_eval split --data-root research\layout_ocr\data\stage2 --out research\layout_ocr\data\stage2_grouped --val-ratio 0.2 --seed 42 --force
```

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

**Annotation quality benchmark** (box + class + teks untuk anotator from-scratch). Ground truth pilot ada di `benchmarks/annotation_pilot_v1/gt.json` (16 crop, 92 box silver reference, 1 box salah label dikeluarkan):

```powershell
python -X utf8 -m research.layout_ocr.annotation_bench score --gt research\layout_ocr\benchmarks\annotation_pilot_v1\gt.json --pred muse=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_muse.json --pred deepseek=research\layout_ocr\benchmarks\annotation_pilot_v1\predictions_deepseek.json --out hasil\annotation_pilot_score.json
```

Metrik: P/R/F1 @ IoU 0.5 (greedy one-to-one per crop/kelas), mean IoU, confusion matrix, error box (`duplicate`, `wrong_class`, `hallucinated`, `missed`), dan akurasi teks memakai aturan `ocr_bench` hanya untuk box yang cocok. Opsi `--iou` untuk uji sensitivitas. Pilot 2026-12-31 di 16 crop yang sama: Muse F1 0.322 / mIoU 0.635 / teks 20 dari 22 box cocok; DeepSeek F1 0.445 / 0.713 / teks 36 dari 39; model kita (Stage-2 YOLO + RapidOCR, `predict_annotations.py`) F1 **0.889** / mIoU 0.867 / teks 54 dari 68 (54/75 GT teks end-to-end vs DeepSeek 36/75, Muse 20/75). Catatan jujur: 16 crop ini dari val-60 yang posternya bocor ke train dan sudah dilihat model kita, jadi 0.889 bukan skor generalisasi. Error model kita yang tersisa: dua baris harga berdempetan tergabung jadi satu box, teks badge multi-baris kecil (`2 Lebih Hemat`, `BELI 2 GRATIS 1`), harga coret 19.900 → 19.000, satu box product_name terlalu tinggi; 13 extra (1 duplikat, 3 salah kelas, 9 halusinasi). Detail di `benchmarks/annotation_pilot_v1/README.md`.

### 9. Colab sekali jalan (laptop tetap ringan)

Jalankan satu cell di Google Colab (T4), bukan di laptop:

```python
!git clone https://github.com/xinrilie/promo-poster-ocr.git
%cd promo-poster-ocr
!python research/layout_ocr/colab/colab_full_run.py --epochs 80 --imgsz 640 --batch 16
```

Script ini otomatis: mount Google Drive, install dependency jika belum ada, download + verifikasi SHA-256 dataset & weights release `v0.4.1`, cek kebocoran split, recreate grouped split (`val_ratio=0.2`, `seed=42`), evaluasi Stage-2 rilis pada grouped val, train Stage-2 di grouped split, evaluasi model baru, lalu jalankan OCR text benchmark. Semua artefak kecil (reports, metrics, `stage2_grouped_best.pt`, skor OCR, `colab_summary.json`) disimpan di `/content/drive/MyDrive/promo_poster_ocr_colab`; checkpoint training ada di subfolder `runs/`.

Opsi: `--export-onnx`, `--skip-ocr`, `--out-dir`, `--work-dir`, `--seed`, `--val-ratio`. Di laptop cukup edit kode + `pytest`; jangan jalankan training/evaluasi YOLO atau sweep OCR lokal.

## Dataset status

Focus merchants (Superindo excluded):

- `data/pool/`: **29 unique posters** — 13 Indomaret, 15 Alfamidi, 1 Alfamart (SHA-256 dedupe).
- `data/stage1/`: **29 labeled posters** (568 `product_card` boxes imported by hash from old labels), split **23 train / 6 val**.
- `data/stage2/cards/`: **568 card crops** exported from Stage-1 GT labels (`--labels-dir`).
- `data/stage2/annotate/`: **300 selected crops** (29 posters, 2–15 crops/poster, min side 48 px) for 8-class annotation.
- `data/stage2/labels_src/`: **300 annotated crops** — 1,429 boxes (product_name 303, product_image 314, normal_price 270, promo_price 326, unit_label 23, discount_badge 52, promo_badge 106, bundle_badge 35), split **240 train / 60 val**. 21 label files were refined in v0.4.0 (dedupe, price class, packaging-only `product_image`, badge/unit fixes).
- **Split leakage (found 2026-12-30):** all 60 val crops come from 25 posters that also appear in train (leak fraction 100%; train has 29 posters, val 25). The existing val-60 is an in-poster sanity check, not a generalization benchmark. A local grouped-by-poster split (`data/stage2_grouped/`, 241 train / 59 val crops from 23 / 6 posters, 0 overlap) can be built with `group_eval split`; it must be retrained on Colab before its metrics are meaningful.
- `benchmarks/ocr_text_v1.json`: oracle-box OCR text benchmark, 16 val crops / 75 text boxes (all rare-class val crops; 1 mislabeled packaging-as-badge box skipped).
- `benchmarks/annotation_pilot_v1/`: annotation pilot on the same 16 crops - 92 silver-reference boxes, prompt, Muse/DeepSeek/our-model predictions, score. Model kita F1 0.889 (leaky val, bukan generalisasi), DeepSeek 0.445, Muse 0.322 @ IoU 0.5; belum gold-standard GT.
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

Latest release: **v0.4.1** — refined 300-crop dataset (21 Stage-2 label files fixed) + Stage-2 weights from v0.3.0 (`92.5%` mAP@0.5 / `70.2%` mAP@50-95 on refined val-60). v0.4.0 retrained weights are superseded (see Training results).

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

- [x] Review all 300 Stage-2 crops in `annotate.py` (1,429 boxes after v0.4.0 audit).
- [x] Train preliminary Stage-1 and Stage-2 YOLO11n on Colab T4 and export ONNX.
- [x] Retrain final Stage-2 on the full 300-crop dataset (240 train / 60 val): v0.3.0 weights score 92.5% / 70.2% on refined val-60 (90.1% / 68.6% on old labels); v0.4.0 retrain (88.3% / 66.5%) regressed on `unit_label`, so v0.4.1 keeps the v0.3.0 weights.
- [ ] Enrich dataset with more Alfamart posters (currently only 1 source poster).
- [ ] Measure per-class mAP@0.5 and end-to-end product–price pairing F1.
- [x] Add grouped-by-poster split/leakage tooling and OCR text benchmark v1 (oracle boxes, 75 boxes).
- [ ] Retrain Stage-2 on the poster-grouped split (Colab) and report grouped per-class metrics + OCR text baseline.
- [ ] Compare against flat 1-stage detector and plain OCR + proximity baseline.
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
