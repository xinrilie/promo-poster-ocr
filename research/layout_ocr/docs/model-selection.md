# Rekomendasi Model OCR Layout-Aware untuk Deteksi Harga Promo
**Tanggal**: 2026-12-27  
**Tujuan**: Model yang bisa pisahkan box product name vs price box di poster promo retail  
**Kriteria**: Gratis, Colab-trainable, akurat

---

## 🎯 Rekomendasi Utama: **YOLOv11 + Custom Training**

### Alasan:
1. **Paling mudah training di Colab** - Ultralytics ecosystem paling matang, banyak tutorial
2. **Dataset receipt tersedia** - bisa transfer learning dari receipt OCR dataset ke poster promo
3. **Pipeline existing bisa dipakai** - YOLO detector (box classifier) → crop → RapidOCR (text recognition)

### Training Workflow:
```
1. Annotate 200-500 poster samples dengan 4 classes:
   - product_name
   - normal_price  
   - discount_price
   - label_text (member/pwp/etc)

2. Transfer learning dari YOLOv11n pretrained
   - Epochs: 100-200
   - GPU: Colab T4 (gratis) cukup
   - Export: ONNX untuk CPU inference

3. Pipeline: Poster → YOLO (detect boxes by class) → RapidOCR per crop → Associate by bbox class
```

---

## 📊 Perbandingan Kandidat

| Model | Stars | License | Training Complexity | Colab-Friendly | Best For |
|-------|-------|---------|---------------------|----------------|----------|
| **YOLOv11** (Ultralytics) | 64.6k | AGPL-3.0 | ⭐⭐⭐⭐⭐ Easiest | ✅ Yes | General object detection, custom classes |
| **DocLayout-YOLO** | 2.3k | AGPL-3.0 | ⭐⭐⭐ Medium | ✅ Yes | Document structure (title/table/text) |
| **PP-Structure** (PaddleOCR) | 95k | Apache-2.0 | ⭐⭐ Complex | ⚠️ Needs PaddleDetection | Existing doc layout (25 classes) |

### Catatan License:
- **AGPL-3.0** (YOLO, DocLayout): Harus open-source kode kalau distribusikan model/aplikasi
- **Apache-2.0** (PaddleOCR): Bebas commercial, tapi training stack lebih ribet

---

## 📦 Dataset untuk Training

### Siap Pakai (Receipt domain - transfer learning):
1. **Voxel51/consolidated_receipt_dataset** (Hugging Face)
   - 800 struk Indonesia
   - 30 classes dengan bbox (menu, subtotal, total, dll)
   - License: CC-BY-4.0

2. **UniqueData/ocr-receipts-text-detection**
   - XML bbox annotations
   - Classes: store, item, date_time, total

### Butuh Annotasi Manual (Poster Promo):
- Source: download_scanharga_posters.py (Indomaret/Alfamart/Alfamidi)
- Tool: annotate_promo_cards.py atau LabelImg/Roboflow
- Minimal: 200-300 poster dengan bbox per class
- Format: YOLO txt (class_id x_center y_center width height normalized)

---

## 🛠️ Tech Stack Recommendation

```yaml
Detection (Layout):
  model: YOLOv11n (nano - fastest for Colab)
  framework: ultralytics
  training: Google Colab (T4 GPU free tier)
  classes: [product_name, normal_price, discount_price, label_text]
  
Recognition (Text):
  keep: RapidOCR (PP-OCRv6 Small)
  reason: Sudah bagus untuk Indonesian text, tinggal perbaiki association logic
  
Pipeline:
  1. YOLO → bbox + class per region
  2. Crop per bbox → RapidOCR
  3. Associate by bbox class (tidak perlu heuristic proximity lagi)
```

---

## 🔬 Untuk Penelitian/Paper

### Judul Potensial:
*"Layout-Aware OCR for Indonesian Retail Promo Posters: A YOLO-Based Approach for Semantic Region Classification"*

### Kontribusi:
1. **Novel dataset**: Annotated Indonesian retail poster dataset (Indomaret/Alfamart)
2. **Method**: Transfer learning dari receipt domain ke poster promo
3. **Baseline comparison**:
   - Traditional: RapidOCR + heuristic proximity
   - Proposed: YOLO layout + RapidOCR
   - Metric: Product-price pairing accuracy

### Evaluation Metrics:
- **Layout detection**: mAP@0.5 per class (product/price box detection accuracy)
- **End-to-end**: Product-Price pairing accuracy (true positive / total pairs)
- **Speed**: FPS inference on CPU vs GPU

---

## 🚀 Next Steps

### Immediate (Week 1-2):
1. ✅ Research done
2. [ ] Setup Colab notebook: Install Ultralytics, test YOLO inference
3. [ ] Download 200 poster samples via download_scanharga_posters.py
4. [ ] Annotate 50 posters manual (validation set)

### Short-term (Week 3-4):
5. [ ] Train YOLOv11n baseline (pretrained → fine-tune)
6. [ ] Integrate YOLO output → RapidOCR pipeline
7. [ ] Evaluate mAP dan product-price accuracy

### Paper Prep:
8. [ ] Annotate full 300 poster dataset
9. [ ] Run baseline comparison experiments
10. [ ] Write methodology + results

---

## 📚 Reference Links

- YOLOv11 Docs: https://docs.ultralytics.com/
- YOLOv11 Colab: https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb
- DocLayout-YOLO: https://github.com/opendatalab/DocLayout-YOLO
- PaddleOCR PP-Structure: https://github.com/PaddlePaddle/PaddleOCR
- Receipt Dataset (HF): https://huggingface.co/datasets/Voxel51/consolidated_receipt_dataset

---

## ⚠️ Important Notes

1. **YOLO AGPL License**: Kalau mau deploy commercial tanpa open-source:
   - Wait for Ultralytics MIT-licensed version
   - Atau pakai PaddleDetection (Apache-2.0, lebih ribet)

2. **Data Labeling Time**: 200 poster × 10 boxes/poster × 2 min/box = ~66 hours
   - Bisa parallelized atau pakai Roboflow auto-labeling assist

3. **Colab Limits**: Free tier cukup untuk training 100 epochs (~2-3 jam)
   - Google Plus: Unlimited background execution

---

**Kesimpulan**: YOLOv11 custom training paling feasible. Dataset receipt bisa bootstrap training, tinggal fine-tune ke poster domain dengan 200-300 annotated samples.

**Teknologi final stack**:
- Detection: YOLOv11n (4 classes: product_name, normal_price, discount_price, label_text)
- Recognition: RapidOCR (keep existing PP-OCRv6)
- Training: Google Colab (T4 GPU free tier)
- Dataset: Transfer learning dari Voxel51/consolidated_receipt_dataset + manual annotation poster Scanharga
