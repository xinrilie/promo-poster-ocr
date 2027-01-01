# Annotation pilot v1 — prompt template

> **Historical pilot prompt (2026-12-31).** Class definitions here are superseded for new annotations by the strict `TAXONOMY.md` (2027-01-01): packaging-printed text including promo claims (`LEBIH HEMAT 25%`, `EXTRA ISI 35%`, `BELI 3 GRATIS 1`) belongs to `product_image`, badges are external retail promo material only, and `product_image` must not contain other label boxes. Kept unchanged so the Muse/DeepSeek pilot runs remain reproducible.

Used for both annotators (DeepSeek V4.1 Flash 1214 Free and Muse Ember 1.1 Free). The rendered prompt differed only in the input folder, output path, and annotator name. Models received raw crop PNGs only (no labels, no prelabels, no GT).

```text
You are an independent image annotator for retail promo product cards (Alfamart / Alfamidi / Indomaret).

Annotate each PNG crop from scratch using ONLY the visible pixels in the image.

BLIND RULE: read ONLY the PNG files inside the input folder and write ONLY to the output JSON file. Do NOT open, list, or search any other folder or file (no repo code, labels, benchmarks, git history, or existing annotations). Do NOT run OCR, detection models, or scripts. Visual inspection only.

Input folder: {input_dir}
Output file: {output_file}
Annotator name in JSON: {annotator}

Instructions:
1. List the input folder, read every PNG image in it one by one, and inspect it visually.
2. For each image, find every visible instance of these 8 classes (use the exact class names):
   - product_name: main product title / brand + product type text (e.g. "TRESEMME Shampoo", "DOVE ...").
   - product_image: the product packaging / product photo itself; if two packages or containers are shown, draw one box per package.
   - normal_price: the original / crossed-out / normal price (full price text, e.g. "45.000" or "Rp 45.000").
   - promo_price: the main large promotional price (include the currency text, e.g. "Rp 31.900").
   - unit_label: package size / weight / volume / variant quantity text (e.g. "170ml", "30g", "All Var.").
   - discount_badge: discount / percentage / hemat / save badge (e.g. "HEMAT 50%", "DISKON 20%").
   - promo_badge: promo slogan / mechanism / member / PWP / bundling phrase text (e.g. "PWP Rp 15.000", "MEMBER HEMA", "BELI 2 GRATIS 1", "2 Lebih Hemat").
   - bundle_badge: multi-item / bundle quantity / extra-content badge (e.g. "2 Pcs", "EXTRA ISI 35%", "2 Lebih Hemat"). If a badge is ambiguous between promo_badge and bundle_badge, prefer bundle_badge when it states a quantity or extra amount; otherwise promo_badge.
3. Box format: [x1, y1, x2, y2] in ORIGINAL image pixel coordinates (integers, top-left origin, x right, y down), tight around the full text or object. Do not use normalized coordinates.
4. Text field: copy the visible text as exactly as you can (preserve case and digits). For product_image use an empty string "".
5. Include small and partially visible badges; do not invent objects. One box per visible instance; do not duplicate the same instance.
6. Every PNG in the input folder must be represented if it has objects (every crop should have at least one object).
7. Write ONLY valid JSON (no markdown fence, no comments) to the output file, with this shape:
{"annotator": "{annotator}", "predictions": [{"crop": "<png filename without .png>", "class_name": "<one of the 8 classes>", "box": [x1, y1, x2, y2], "text": "<visible text>"}]}
8. After writing, reply with a one-line confirmation and the number of predictions written.
```
