from __future__ import annotations

import numpy as np
from PIL import Image

from research.layout_ocr import prelabel_elements, schema
from research.layout_ocr.prelabel_elements import OcrLine


def _classes_map(elements):
    names = schema.STAGE2_CLASSES
    result: dict[str, list[tuple[int, int, int, int]]] = {}
    for class_id, x1, y1, x2, y2 in elements:
        result.setdefault(names[class_id], []).append((x1, y1, x2, y2))
    return result


def test_heuristic_elements_separates_name_badges_normal_and_promo_prices():
    lines = [
        OcrLine("Periode: 15 - 28 Oktober 2026", (40, 15, 440, 50), 0.98),
        OcrLine("TELUR", (45, 70, 190, 115), 1.0),
        OcrLine("Ayam Negeri", (45, 110, 235, 145), 1.0),
        OcrLine("Pack Isi 10 butir", (45, 138, 255, 165), 1.0),
        OcrLine("HEMAT", (585, 35, 715, 120), 1.0),
        OcrLine("HINGGA", (585, 65, 690, 130), 1.0),
        OcrLine("40%", (530, 80, 720, 210), 1.0),
        OcrLine("EXTRA DISKON", (750, 20, 975, 50), 1.0),
        OcrLine("RP 3.000", (745, 45, 990, 95), 1.0),
        OcrLine("23.000", (965, 185, 1085, 230), 1.0),
        OcrLine("PWP", (890, 230, 1030, 285), 1.0),
        OcrLine("Rp", (810, 280, 850, 315), 1.0),
        OcrLine("16.500", (845, 275, 1050, 370), 1.0),
        OcrLine("BRI", (835, 385, 880, 415), 1.0),
        OcrLine("13.500", (875, 375, 1000, 435), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 1100, 450))

    assert grouped["product_name"] == [(45, 70, 255, 165)]
    assert grouped["discount_badge"] == [(530, 35, 720, 210)]
    assert sorted(grouped["promo_badge"]) == [(745, 20, 990, 95), (890, 230, 1030, 285)]
    assert grouped["normal_price"] == [(965, 185, 1085, 230)]
    assert sorted(grouped["promo_price"]) == [(810, 275, 1050, 370), (875, 375, 1000, 435)]
    assert "product_image" not in grouped
    assert "unit_label" not in grouped


def test_heuristic_elements_single_price_unit_and_lower_stray_text_is_ignored():
    lines = [
        OcrLine("Minyak Goreng", (10, 8, 180, 32), 1.0),
        OcrLine("15.000", (10, 80, 120, 120), 1.0),
        OcrLine("/pck", (125, 95, 170, 120), 1.0),
        OcrLine("Bango", (100, 190, 160, 215), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 200, 400))

    assert grouped["product_name"] == [(10, 8, 180, 32)]
    assert grouped["promo_price"] == [(10, 80, 120, 120)]
    assert grouped["unit_label"] == [(125, 95, 170, 120)]
    assert "normal_price" not in grouped


def test_heuristic_elements_bundle_badge_and_rp_per_unit_without_digits():
    lines = [
        OcrLine("Indomie Goreng", (10, 8, 190, 35), 1.0),
        OcrLine("BELI 2", (20, 200, 110, 230), 1.0),
        OcrLine("GRATIS 1", (20, 228, 140, 260), 1.0),
        OcrLine("Rp/pck", (20, 300, 100, 325), 1.0),
        OcrLine("8.500", (120, 295, 220, 340), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 260, 380))

    assert grouped["bundle_badge"] == [(20, 200, 140, 260)]
    assert grouped["unit_label"] == [(20, 300, 100, 325)]
    assert grouped["promo_price"] == [(120, 295, 220, 340)]


def test_write_prelabels_writes_yolo_labels_for_each_image(tmp_path):
    images_dir = tmp_path / "crops"
    images_dir.mkdir()
    Image.fromarray(np.full((140, 200, 3), 255, dtype=np.uint8)).save(images_dir / "poster__card_01.png")

    def fake_ocr_lines(_image):
        return [
            OcrLine("Minyak Goreng", (10, 10, 180, 35), 1.0),
            OcrLine("15.000", (10, 80, 120, 120), 1.0),
            OcrLine("/pck", (125, 95, 170, 120), 1.0),
        ]

    out = tmp_path / "labels_auto"
    summary = prelabel_elements.write_prelabels(images_dir, out, fake_ocr_lines)

    assert summary["images"] == 1
    assert summary["boxes"] == 3
    label_path = out / "poster__card_01.txt"
    assert label_path.exists()
    rows = schema.load_yolo_labels(label_path, len(schema.STAGE2_CLASSES))
    assert sorted(int(row[0]) for row in rows) == [0, 3, 4]
    pixels = sorted(
        schema.yolo_to_box(int(cls), cx, cy, bw, bh, 200, 140)[1:]
        for cls, cx, cy, bw, bh in rows
    )
    assert pixels == sorted([(10, 10, 180, 35), (10, 80, 120, 120), (125, 95, 170, 120)])

def test_heuristic_elements_keeps_bottom_product_block_and_sizes_as_unit_labels():
    # Alfamidi-style card: promo price in the middle, product description below it.
    lines = [
        OcrLine("Rp", (80, 20, 95, 45), 1.0),
        OcrLine("38.500", (95, 15, 200, 60), 1.0),
        OcrLine("STELLA", (150, 65, 200, 75), 1.0),
        OcrLine("Aerosol Raja Ampat", (90, 80, 240, 95), 1.0),
        OcrLine("Refill 160+65ml", (120, 95, 240, 110), 1.0),
        OcrLine("M60,", (10, 130, 70, 145), 1.0),
        OcrLine("L54,", (10, 145, 65, 160), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 260, 240))

    assert grouped["product_name"] == [(90, 65, 240, 110)]
    assert grouped["unit_label"] == [(10, 130, 70, 160)]
    assert grouped["promo_price"] == [(80, 15, 200, 60)]


def test_heuristic_elements_detects_misread_prices_and_variant_lines_with_prices():
    lines = [
        OcrLine("Wardah", (10, 10, 180, 35), 1.0),
        OcrLine("43.900", (158, 214, 261, 238), 1.0),
        OcrLine("Rp", (35, 236, 77, 269), 1.0),
        OcrLine("37.500", (54, 229, 264, 305), 1.0),
        OcrLine("Var.UV Shield SPF 50+ 25ml,", (18, 297, 268, 325), 1.0),
        OcrLine("Acne SPF35++ 35ml RP33.900", (6, 320, 269, 351), 1.0),
        OcrLine("CHARM", (100, 6, 236, 38), 1.0),
        OcrLine("Sirih 29cm 17p Rp17.900", (2, 312, 235, 347), 1.0),
        OcrLine("Rn26.900", (2, 87, 54, 101), 1.0),
        OcrLine("Re12.000m2p", (5, 81, 76, 93), 1.0),
        OcrLine("R39.900", (0, 218, 233, 306), 1.0),
        OcrLine("33:900", (149, 36, 184, 49), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 275, 480))

    promo = sorted(grouped["promo_price"])
    assert (188, 320, 269, 351) in promo  # variant line keeps its price sub-box
    assert (154, 312, 235, 347) in promo
    assert (0, 218, 233, 306) in promo  # misread "R39.900" merged
    assert (2, 87, 54, 101) in grouped["normal_price"]  # misread "Rn26.900" price above bigger promo
    assert (5, 81, 76, 93) in promo or (5, 81, 76, 93) in grouped.get("normal_price", [])
    assert (149, 36, 184, 49) in grouped["normal_price"]
    assert grouped["unit_label"]

def test_heuristic_elements_currency_attaches_to_promo_baseline_not_normal_price():
    # Vidoran-style card: "Rp" sits between the struck price and the promo price.
    lines = [
        OcrLine("VIDORAN", (4, 5, 168, 41), 1.0),
        OcrLine("70.900", (7, 204, 101, 229), 1.0),
        OcrLine("Rp", (6, 231, 52, 268), 1.0),
        OcrLine("65.900", (21, 226, 237, 296), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 238, 297))

    assert grouped["normal_price"] == [(7, 204, 101, 229)]
    assert grouped["promo_price"] == [(6, 226, 237, 296)]


def test_heuristic_elements_top_right_block_becomes_bundle_badge_not_product_name():
    lines = [
        OcrLine("ICHITAN", (5, 3, 35, 12), 1.0),
        OcrLine("Thai Milk Tea/Coffoe!", (6, 12, 72, 19), 1.0),
        OcrLine("Green Tea 310ml bu", (6, 19, 70, 27), 1.0),
        OcrLine("2", (77, 2, 104, 30), 1.0),
        OcrLine("Hebit", (90, 1, 135, 30), 1.0),
        OcrLine("Rp15.000r2", (3, 92, 90, 110), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 139, 111))

    assert grouped["product_name"] == [(5, 3, 72, 27)]
    assert grouped["bundle_badge"] == [(77, 1, 135, 30)]
    assert grouped["promo_price"] == [(3, 92, 90, 110)]

def test_heuristic_elements_price_suffix_plus_two_is_not_bundle_badge():
    lines = [
        OcrLine("ICHITAN", (5, 3, 35, 12), 1.0),
        OcrLine("o17.000+2", (4, 82, 79, 93), 1.0),
        OcrLine("Rp15.000r2", (3, 92, 90, 110), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 139, 111))

    assert grouped["normal_price"] == [(4, 82, 79, 93)]
    assert grouped["promo_price"] == [(3, 92, 90, 110)]
    assert "bundle_badge" not in grouped


def test_heuristic_elements_percent_description_is_text_but_discount_phrases_stay_badges():
    lines = [
        OcrLine("Moisturizer 5% Pomegranate", (10, 10, 260, 35), 1.0),
        OcrLine("15.000", (200, 160, 340, 210), 1.0),
        OcrLine("HEMAT 25%", (400, 20, 520, 45), 1.0),
        OcrLine("POTONGAN 5.000", (400, 95, 550, 120), 1.0),
        OcrLine("2 Lebih Hemat", (400, 170, 520, 195), 1.0),
        OcrLine("2/3 LEBIH HEMAT", (400, 245, 540, 270), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 600, 300))

    assert grouped["product_name"] == [(10, 10, 260, 35)]
    assert grouped["discount_badge"] == [(400, 20, 520, 45), (400, 95, 550, 120)]
    assert grouped["promo_badge"] == [(400, 170, 520, 195)]
    assert grouped["bundle_badge"] == [(400, 245, 540, 270)]


def test_heuristic_elements_merges_split_lebih_hemat_phrase_into_promo_badge():
    lines = [
        OcrLine("LE MINERALE", (5, 10, 150, 35), 1.0),
        OcrLine("15.000", (200, 300, 340, 360), 1.0),
        OcrLine("2", (300, 200, 340, 230), 1.0),
        OcrLine("Lebih", (335, 201, 395, 215), 1.0),
        OcrLine("Hemat", (335, 214, 395, 232), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 500, 420))

    assert grouped["promo_badge"] == [(300, 200, 395, 232)]
    assert "discount_badge" not in grouped
    assert grouped["product_name"] == [(5, 10, 150, 35)]


def test_heuristic_elements_top_right_packaging_cluster_is_not_a_badge():
    lines = [
        OcrLine("LE MINERALE", (5, 10, 150, 35), 1.0),
        OcrLine("Air Mineral 6x330ml bdd", (5, 32, 200, 50), 1.0),
        OcrLine("Air Mineral", (330, 150, 430, 168), 1.0),
        OcrLine("Kemasan", (330, 170, 410, 185), 1.0),
        OcrLine("330ml", (330, 190, 390, 215), 1.0),
        OcrLine("Indomaret", (330, 220, 430, 240), 1.0),
        OcrLine("9.950", (320, 380, 460, 440), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 500, 500))

    assert grouped["product_name"] == [(5, 10, 200, 50)]
    assert "bundle_badge" not in grouped
    assert "promo_badge" not in grouped
    assert "unit_label" not in grouped


def test_heuristic_elements_size_and_variant_lines_nested_in_product_block():
    lines = [
        OcrLine("SOKLIN", (101, 3, 234, 42), 1.0),
        OcrLine("2xSoftergent/", (58, 37, 234, 69), 1.0),
        OcrLine("Power Det", (101, 62, 234, 91), 1.0),
        OcrLine("1.3/1.4Kg", (109, 88, 234, 120), 1.0),
        OcrLine("All Var.", (140, 114, 233, 143), 1.0),
        OcrLine("29.900", (27, 238, 236, 316), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 237, 317))

    assert grouped["product_name"] == [(58, 3, 234, 143)]
    assert grouped["unit_label"] == [(109, 88, 234, 143)]
    assert grouped["promo_price"] == [(27, 238, 236, 316)]


def test_heuristic_elements_prefers_top_left_product_block_over_bottom_packaging_print():
    lines = [
        OcrLine("BIMOLI", (32, 65, 192, 106), 1.0),
        OcrLine("Minyak Goreng", (29, 99, 246, 142), 1.0),
        OcrLine("2L pch", (29, 127, 129, 168), 1.0),
        OcrLine("STASIL PANASNYA", (431, 306, 515, 321), 1.0),
        OcrLine("MATANG LUARDALAM", (422, 321, 524, 335), 1.0),
        OcrLine("40.900", (819, 295, 1100, 415), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 1123, 422))

    assert grouped["product_name"] == [(29, 65, 246, 168)]
    assert grouped["unit_label"] == [(29, 127, 129, 168)]
    assert grouped["promo_price"] == [(819, 295, 1100, 415)]


def test_heuristic_elements_merges_price_fragments_and_stacks_similar_height_prices():
    lines = [
        OcrLine("INDOMARET", (19, 11, 163, 34), 1.0),
        OcrLine("Air Mineral btl 24x200ml", (19, 32, 232, 52), 1.0),
        OcrLine("21.000", (322, 330, 479, 405), 1.0),
        OcrLine("18", (278, 441, 383, 518), 1.0),
        OcrLine(".500", (364, 445, 469, 494), 1.0),
        OcrLine("Harga/pck", (389, 375, 466, 395), 1.0),
        OcrLine("Harga/pck", (370, 490, 466, 516), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 494, 519))

    assert grouped["normal_price"] == [(322, 330, 479, 405)]
    assert grouped["promo_price"] == [(278, 441, 469, 518)]
    assert sorted(grouped["unit_label"]) == [(370, 490, 466, 516), (389, 375, 466, 395)]


def test_heuristic_elements_contextual_three_digit_price_and_stacked_normal_price():
    lines = [
        OcrLine("HI-SUN", (151, 80, 197, 93), 1.0),
        OcrLine("32.900", (63, 39, 201, 88), 1.0),
        OcrLine("380", (158, 37, 194, 49), 1.0),
        OcrLine("HI-SUN", (152, 167, 196, 181), 1.0),
        OcrLine("Body Serum Glow Boost.", (75, 179, 196, 192), 1.0),
        OcrLine("Soothing 200g", (122, 190, 197, 205), 1.0),
        OcrLine("51.900", (159, 124, 194, 137), 1.0),
        OcrLine("Rp", (70, 134, 92, 151), 1.0),
        OcrLine("44.900", (85, 134, 198, 169), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 204, 213))

    assert sorted(grouped["normal_price"]) == [(158, 37, 194, 49), (159, 124, 194, 137)]
    assert sorted(grouped["promo_price"]) == [(63, 39, 201, 88), (70, 134, 198, 169)]


def test_heuristic_elements_three_digit_packaging_number_outside_price_zone_is_not_price():
    lines = [
        OcrLine("MAMA LEMON", (3, 0, 371, 39), 1.0),
        OcrLine("684", (195, 226, 226, 239), 1.0),
        OcrLine("10.600", (271, 239, 375, 271), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 391, 399))

    assert "normal_price" not in grouped
    assert grouped["promo_price"] == [(271, 239, 375, 271)]


def test_heuristic_elements_top_right_short_logo_falls_back_to_promo_badge():
    lines = [
        OcrLine("AYO MAAN", (139, 33, 207, 49), 1.0),
        OcrLine("BUAH", (134, 44, 201, 65), 1.0),
        OcrLine("6.290", (124, 162, 168, 182), 1.0),
        OcrLine("5.990", (39, 174, 177, 229), 1.0),
        OcrLine("LENGKENG Bangkok", (33, 227, 204, 250), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 234, 268))

    assert grouped["promo_badge"] == [(134, 33, 207, 65)]
    assert grouped["product_name"] == [(33, 227, 204, 250)]
    assert grouped["normal_price"] == [(124, 162, 168, 182)]
    assert grouped["promo_price"] == [(39, 174, 177, 229)]


def test_heuristic_elements_drops_fine_print_disclaimers():
    lines = [
        OcrLine("CHARM", (37, 35, 69, 50), 1.0),
        OcrLine("15.900", (60, 83, 196, 128), 1.0),
        OcrLine('midi" keterangan lebih lanjut hubungi Cus', (0, 215, 206, 231), 1.0),
        OcrLine("ll promo yang bertanda midikriing", (0, 229, 174, 241), 1.0),
    ]

    grouped = _classes_map(prelabel_elements.heuristic_elements(lines, 207, 254))

    assert grouped["product_name"] == [(37, 35, 69, 50)]
    assert grouped["promo_price"] == [(60, 83, 196, 128)]
    assert "promo_badge" not in grouped
