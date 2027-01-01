# Taksonomi anotasi elemen promo (Stage-2)

Berlaku untuk label Stage-2, adjudikasi `gt_adjudicated.json`, dan prelabel model mulai 2026-12-31 (diperketat 2027-01-01). Aturan ini menggantikan definisi longgar di `prompt_template.md` untuk anotasi baru.

## Prinsip umum

- Satu instance/teks = satu box tight. Jangan membuat box duplikat atau box yang tumpang tindih untuk instance yang sama.
- Semua teks/klaim yang tercetak di kemasan produk—baik non-promo (merek, logo, klaim produk) maupun promo (mis. `LEBIH HEMAT 25%`, `EXTRA ISI 35%`, `BELI 3 GRATIS 1`, `+1`, persen)—**bukan badge**; itu bagian dari `product_image`. Badge hanya untuk materi promo tambahan dari retail yang terpisah dari kemasan (price tag, shelf sticker, hanging tag).
- `product_image` harus bersih: tidak boleh ada box label lain (`product_name`, `unit_label`, harga, badge) di dalamnya. Jika teks retail menimpa foto produk, kecilkan box `product_image` ke area produk yang bersih atau hapus box jika produk tidak terlihat. Pengecualian hanya badge retail eksternal yang terpaksa masuk bbox `product_image` diagonal dan dicatat eksplisit di allowlist audit.
- Harga tidak boleh masuk ke box non-harga (`product_name`, `unit_label`, badge).
- Jika satu objek ambigu, ikuti urutan aturan di bawah dan catat di `adjudication_notes`.

## Definisi kelas

| Kelas | Isi | Contoh |
| --- | --- | --- |
| `product_name` | Merek + nama produk + varian utama | `TRESEMME Shampoo`, `LARISST Facial Tissue 2 Ply 2x200's pck`, `Var. Keratin Smth` |
| `unit_label` | Teks ukuran/berat/volume/kuantitas yang berdiri sendiri (bukan baris utama nama produk) | `170ml All Var.`, `Mask 30g` |
| `product_image` | Kemasan/foto produk; satu box per kemasan yang terlihat; bersih tanpa label lain di dalamnya | dua bungkus Milton = dua box |
| `normal_price` | Harga normal/coret, biasanya lebih kecil | `45.000`, `Rp 17.000 /2 btl` |
| `promo_price` | Harga promo utama yang besar; sertakan `Rp` bila terlihat | `Rp 31.900`, `Rp 15.000/2 btl` |
| `discount_badge` | Materi promo retail (terpisah dari kemasan) berisi diskon/persen/hemat nominal | `HEMAT 40%`, `MEMBER HEMAT 20%`, `Diskon` |
| `bundle_badge` | Materi promo retail berisi jumlah item/bundel/beli-x-gratis-y | `BELI 2 GRATIS 1`, `2 Pcs`, `BELI 4 HANYA`, `Beli 2 Harga/pck`, `2 Lebih Hemat` |
| `promo_badge` | Materi promo retail berisi slogan/mechanism/member tanpa persen dan tanpa jumlah item | `TEBUS`, `PWP`, `MEMBER HEMAT`, `KHUSUS MEMBER`, `HARGA SPESIAL` |

## Aturan batas yang rawan

### `unit_label` vs `product_name`
- Ukuran yang menempel dalam satu baris dengan nama produk tetap di `product_name` (contoh: `LARISST Facial Tissue 2 Ply 2x200's pck`).
- Ukuran yang merupakan baris/frasa terpisah menjadi `unit_label` (contoh: `170ml All Var.`, `Mask 30g`).
- Nama varian tanpa ukuran adalah `product_name` (contoh: `Var. Keratin Smth`).
- Jika label dua baris berada di samping harga, pecah per baris: varian ke `product_name`, ukuran ke `unit_label`, harga ke `promo_price`. Jangan membuat box `unit_label` yang menelan harga.

### Harga
- Dua baris harga yang berdempetan tetap dua box terpisah (`normal_price` dan `promo_price`); jangan digabung.
- Sertakan akhiran satuan pada baris harga yang sama (contoh `Rp 17.000 /2 btl`) selama tidak menabrak baris harga lain.
- Box `unit_label` tidak boleh memuat nominal harga.

### Badge (urutan prioritas)
1. **Bundle** jika ada jumlah item/kemasan atau mekanisme beli-x-gratis-y: `BELI 2 GRATIS 1`, `2 Pcs`, `BELI 4 HANYA`, `Beli 2 Harga/pck`, `2 Lebih Hemat` → `bundle_badge`.
2. **Diskon** jika ada persen/potongan eksplisit atau kata diskon, tanpa jumlah item, dan merupakan materi promo retail eksternal: `HEMAT 20%`, `HEMAT HINGGA 40%`, `MEMBER HEMAT 20%`, `Diskon` → `discount_badge`. (Klaim promo yang tercetak di kemasan seperti `LEBIH HEMAT 25%` dan `EXTRA ISI 35%` bukan badge — lihat aturan 4.)
3. **Promo lain** jika hanya slogan/mechanism/member: `TEBUS`, `PWP`, `MEMBER HEMAT`, `KHUSUS MEMBER`, `HARGA SPESIAL` → `promo_badge`.
4. **Teks kemasan** (merek/logo/klaim produk, termasuk klaim promo yang tercetak di kemasan seperti `LEBIH HEMAT 25%`, `EXTRA ISI 35%`, `BELI 3 GRATIS 1`, `24 JAM`, `READY TO GO`, `47%` yang bukan diskon) **bukan badge**; sudah tercakup `product_image`. Aturan 1-3 hanya untuk badge retail tambahan yang terpisah dari kemasan.

### `product_image`
- Satu box per kemasan yang terlihat; jangan satu box besar yang menggabungkan dua kemasan berbeda.
- Box harus bersih: tidak ada box label lain (`product_name`, `unit_label`, `normal_price`, `promo_price`, badge) di dalamnya. Teks/klaim yang tercetak di kemasan—termasuk persen, `+1`, `LEBIH HEMAT 25%`, `EXTRA ISI 35%`, `BELI 3 GRATIS 1`—menjadi bagian `product_image`, bukan box terpisah.
- Jika teks/label retail menimpa foto produk, kecilkan box `product_image` ke bagian produk yang tidak tertimpa; jika produk tidak terlihat, jangan buat box `product_image`.
- Pengecualian: badge retail eksternal yang secara geometri terpaksa masuk bbox `product_image` diagonal boleh dipertahankan dan dicatat di allowlist audit (contoh: `c87e937cdc241866__card_09` `HARGA SPESIAL`). Badge retail eksternal biasa harus dirapikan box `product_image`-nya (contoh: `a3549cd37ebcbc9d__card_23`).

## Aturan prelabel model (`predict_annotations.py`)

- Box sekelas yang beririsan (IoU >= 0.5 atau containment >= 0.7) digabung; box dengan area terbesar dipertahankan.
- Semua label non-`product_image` yang berada di dalam box `product_image` (containment >= 0.8) dibuang, termasuk badge dengan teks promo yang tercetak di kemasan.
- `needs_review = true` jika: confidence < 0.4; teks OCR kosong untuk kelas teks; harga gagal di-parse atau nominalnya < Rp 100; badge tanpa keyword promo. Prelabel yang ditandai wajib direview manusia.

## Adjudikasi pilot v1 (2026-12-31, direvisi 2027-01-01)

`gt.json` (92 box, 75 berteks) tidak diubah. `gt_adjudicated.json` versi `1.2-adjudicated` (93 box, 74 berteks) berisi adjudikasi awal 2026-12-31 lalu direvisi 2027-01-01 mengikuti aturan `product_image` bersih:
1. `525a53e7101ffee2__card_01`: tambah dua `product_image` (dua bungkus Milton yang sebelumnya tidak berlabel).
2. `c87e937cdc241866__card_04`: `bundle_badge` `Harga/pck` → band penuh `Beli 2 Harga/pck`.
3. `169d4a24078a2c9e__card_06`: `unit_label` yang menelan harga dipecah menjadi `product_name` `Var. Keratin Smth`, `unit_label` `Mask 30g`, dan `promo_price` `Rp 6.900`.
4. `d88c9373b3cc4bc6__card_06`: badge `LEBIH HEMAT 25%` dihapus — teks tercetak di kemasan, sudah tercakup `product_image` (sempat dinormalisasi ke `discount_badge` pada adjudikasi awal, lalu dibatalkan oleh aturan ketat 2027-01-01).
5. `d88c9373b3cc4bc6__card_07`: badge `EXTRA ISI 35%` dihapus — teks tercetak di kemasan, sudah tercakup `product_image`.
6. `c87e937cdc241866__card_04`: `product_image` `[13, 62, 158, 209]` → `[13, 62, 158, 160]` agar `normal_price` `17.900` `[65, 161, 143, 187]` tidak lagi berada di dalam `product_image`.

Ringkasan perubahan label Stage-2 terkait aturan ketat 2027-01-01 (backup `labels_src_backup_pre_clean_product_image` lalu `labels_src_backup_pre_nested_cleanup`, salinan `labels/train|val` disinkronkan): 6 badge promo tercetak dihapus, 1 `product_image` dipecah, 11 `product_image` dikecilkan, 7 `product_image` palsu/duplikat dihapus (4 di antaranya crop tanpa produk terlihat yang kini masuk `missing_product_image`), ditambah 2 `promo_badge` → `discount_badge`. Total `labels_src` = 305 file / 1,407 box.

Review per-crop `unit_label` (2027-01-01, backup `labels_src_backup_pre_unit_label_fix`, salinan `labels/train|val` disinkronkan): 9 crop diperbaiki mengikuti batas `unit_label` vs `product_name` — varian+ukuran satu baris jadi `product_name`, ukuran baris terpisah tetap `unit_label`, blok multi-baris dipecah, dan `product_name` dikecilkan agar tidak menelan `unit_label`. Total `labels_src` = 305 file / 1,408 box (product_name 310, product_image 308, normal_price 270, promo_price 326, unit_label 16, discount_badge 49, promo_badge 101, bundle_badge 28); audit high=0, medium=21 (semua `price_too_tall`), review=25, `unit_label_overlap_name`=0, `unit_label_oversized`=0.

Review `price_too_tall` (2027-01-01, backup `labels_src_backup_pre_price_tall_fix`, salinan `labels/train|val` disinkronkan): 17 box `promo_price` dirapatkan ke teks harga saja (tidak lagi mencakup harga coret `normal_price` dan/atau `product_name`), 3 tepi atas `product_name` ikut dirapikan (`1689f...card_34`, `9d0f...card_06`, `9d0f...card_12`); 4 `normal_price` besar di `edae...card_02/03/06/08` dipertahankan karena box sudah pas (false positive rasio). Audit final: 305 file / 1,408 box, high=0, medium=4 (semua `normal_price` `price_too_tall` valid), review=25.
