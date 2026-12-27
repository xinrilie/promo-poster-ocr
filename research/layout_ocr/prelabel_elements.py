"""Generate draft Stage-2 YOLO labels from RapidOCR text boxes plus layout heuristics.

Pre-labels are starting boxes for manual review in `annotate.py`:
text classes only (product_name, normal_price, promo_price, unit_label, and
the three badge classes). `product_image` stays manual.

v3 heuristics (2026-12-27), tuned on 90 annotated Stage-2 crops (miss=11/extra=31 vs v2 32/50):
- Extended ignore patterns (keterangan/hubungi/promo yang bertanda fine print)
- Price fragment merge ("Li22." + ".700" -> "22.700")
- Badge phrase merge ("2 Lebih Hemat" split lines, "Beli2 Gratis 1" fragments)
- Contextual 3-digit price (380 top-right -> normal_price)
- topgate product_name picker (prefer top-left over bottom packaging/fine print)
- Nested unit_label lines inside product_name kept (newer annotation convention)
- Tighter badge fallback (top-right geo + length constraints)
"""
from __future__ import annotations

import argparse
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image

from . import schema

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OCR_CLASSES = schema.OCR_CLASSES
CLASS_IDS = {name: index for index, name in enumerate(schema.STAGE2_CLASSES)}

_IGNORE_RE = re.compile(
    r"(\bperiode\b|\bberlaku\b|\bsyarat\b|\bketentuan\b|\bselama\b|\bpersediaan\b"
    r"|www\.|\.com\b|\.co\.id\b|\.id\b"
    r"|\b(?:luar|luor)\s+(?:pulau|pulou)\b|\b(?:pulau|pulou)\s+(?:jawa|jowa)\b"
    r"|\bkhusus\s+(?:luar|luor)\b|\bkec\.?\s+[a-z]|\bkecuali\b|\bnasional\b"
    r"|\b(?:customer|stomer|costumer|konsumen)\s+care\b|\bmengatas\s*namakan\b"
    r"|\b(?:pengundian|ngundian)\b|\btoko\s+offline\b|\bcall\s*center\b"
    r"|\b(?:hidangan|bekal|hajatan)\b|\bcocok\s+untuk\b|\bberlaku\s+hanya\b"
    r"|\b(?:selama|sampai|hingga)\s+persediaan\b|\bs\.?&?\.?k\b"
    r"|\bketerangan\s+lebih\s+lanjut\b|\bhubungi\b|\bpromo\s+yang\s+bertanda\b)",
    re.I,
)
_BANK_RE = re.compile(
    r"^(bri|brimo|bri\s*mo|bca|bni|mandiri|shopeepay|shopee\s*pay|gopay|dana|ovo|qris"
    r"|linkaja|kredivo|akulaku|icbc|permata|danamon|cimb|maybank|allobank|blu|seabank|jago|klikbca)$",
    re.I,
)
_DISCOUNT_WORD_RE = re.compile(r"\b(hemat|discount|potongan|hingga)\b", re.I)
_DISKON_RE = re.compile(r"\bdiskon\b", re.I)
_BUNDLE_RE = re.compile(
    r"\bbeli\s*\d*.*\bgratis\b|\bbuy\s*\d*.*\bgratis\b|\bgratis\s*\d+\b",
    re.I,
)
_SINGLE_BELI_RE = re.compile(r"\b(?:beli|buy|bonus)\s*\d*\b", re.I)
_BUNDLE_PLUS_RE = re.compile(r"\d\s*\+\s*\d")
_VOLUME_UNIT_RE = re.compile(
    r"\b(?:ml|gr|gram|kg|ltr|liter)\b|\d\s*(?:ml|gr|gram|kg|ltr|liter|pcs|pck|btl|sachet)\b",
    re.I,
)
_SIZE_CODE_RE = re.compile(r"^\s*(XXL|XL|L|M|S)\s*\d{1,3}\s*[, .\s]*$", re.I)
_CM_SIZE_RE = re.compile(r"\b\d+\s*cm\b", re.I)
_P_COUNT_RE = re.compile(r"\b\d+\s*(?:/\s*\d+\s*)?p\b", re.I)
_ONLY_COUNT_RE = re.compile(r"^\s*\d+\s*(p|pcs|pack|pck)\s*[, .\s]*$", re.I)
_ALL_VAR_RE = re.compile(r"^(?:all|semua)\s+var(?:ian|iant|\.)?\s*$", re.I)
_SIZE_SPEC_RE = re.compile(
    r"\b\d+(?:[.,/]\d+)*\s*(?:ml|l|gr|g|gram|kg|pcs|pc|pck|pack|tpk|pch|btl|botol"
    r"|sachet|sct|tab|tube|roll|lembar|butir|buah|bdd|dus|box|karton|bks|bungkus"
    r"|pouch|pak)\b",
    re.I,
)
_SIZE_TOKEN_RE = re.compile(
    r"\b(?:pck|pack|tpk|pch|btl|botol|bdd|sct|sachet|dus|box|karton|bks|bungkus|pouch|pak|pcs|pc)\b",
    re.I,
)
_PROMO_AMOUNT_RE = re.compile(
    r"\b(extra|ekstra)\s+(diskon|promo|murah)\b|\bpotongan\b|\bcashback\b", re.I
)
_BUNDLE_UNIT_RE = re.compile(r"^\d+\s*(pcs|pack|pak)$", re.I)
_PROMO_RE = re.compile(
    r"\b(member|khusus|tebus|pwp|promo|heboh|gratis|spesial)\b"
    r"|\bextra\s+(diskon|promo|murah)\b|\bharga\s+(spesial|heboh|murah)\b"
    r"|\b(?:lebih|ebih)\s+hemat\b",
    re.I,
)
_UNIT_RE = re.compile(
    r"(/\s*(pck|pc|pcs|kg|gr|gram|g|ml|l|ltr|liter|btl|pack|pak|sct|sachet|dus|box|karton"
    r"|bks|bungkus|tab|tube|roll|lembar|butir|buah|pouch|botol|kaleng)\b)"
    r"|(\bper\s+(kg|pcs|pc|pack|btl|ltr|liter|gram|gr|butir|buah|sachet|pouch|botol)\b)",
    re.I,
)
_CURRENCY_RE = re.compile(r"^(rp|idr)\.?$", re.I)
_PRICE_RE = re.compile(
    r"(?i)(?:rp\.?\s*\d[\d.,:]*|[a-z]{0,3}\d{1,3}(?:[.,:]\d{3})+|\b\d{4,6}\b)"
)
_NUM_PRICE_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")
_PURE_FRAG_RE = re.compile(r"^(?:rp\.?\s*)?[a-z]{0,3}[\d.,:]+$", re.I)
_BADGE_PCT_WORDS = re.compile(
    r"\b(?:hemat|diskon|discount|potongan|off|member|sale|hingga)\b", re.I
)

# v3 defaults
_GAP_FACTOR = 0.6
_HEIGHT_RATIO = 1.75
_OVERLAP_FRAC = 0.25

@dataclass(frozen=True)
class OcrLine:
    text: str
    box: tuple[int, int, int, int]
    score: float = 1.0

OcrLinesFunc = Callable[[np.ndarray], Sequence[OcrLine]]
Box = tuple[int, int, int, int]

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()

def _union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

def _gap_x(a: Box, b: Box) -> int:
    return max(a[0], b[0]) - min(a[2], b[2])

def _gap_y(a: Box, b: Box) -> int:
    return max(a[1], b[1]) - min(a[3], b[3])

def _is_size_line(t: str) -> bool:
    if _SIZE_CODE_RE.match(t) or _ONLY_COUNT_RE.match(t):
        return True
    if _CM_SIZE_RE.search(t) and _P_COUNT_RE.search(t):
        return True
    if _ALL_VAR_RE.match(t):
        return True
    match = _SIZE_SPEC_RE.search(t)
    if match is None:
        return False
    if re.search(r"\d\s*[x×]\s*\d", t):
        return False
    rest = t[: match.start()] + " " + t[match.end():]
    rest = _SIZE_TOKEN_RE.sub(" ", rest)
    rest = re.sub(r"(?i)\b(?:all|semua)?\s*var(?:ian|iant)?\.?\b", " ", rest)
    rest = re.sub(r"(?i)\b(?:all|semua)\b", " ", rest)
    words = re.findall(r"[A-Za-z]{2,}", rest)
    return len(words) == 0

def _classify_text(text: str) -> str:
    t = _norm(text)
    if not t or _IGNORE_RE.search(t) or _BANK_RE.match(t):
        return "ignore"
    if _CURRENCY_RE.match(t):
        return "currency"
    if re.match(r"(?i)var\.?\b", t):
        return "unit_label"
    has_price = bool(_PRICE_RE.search(t))
    if _BUNDLE_RE.search(t) or _BUNDLE_UNIT_RE.match(t):
        return "bundle_badge"
    if re.search(r"\d\s*/\s*\d\s+(?:lebih|ebih)\s+hemat\b", t, re.I):
        return "bundle_badge"
    if _PROMO_RE.search(t):
        return "promo_badge"
    pct_badge = ("%" in t) and (len(t) <= 16 or bool(_BADGE_PCT_WORDS.search(t)))
    if pct_badge or _DISCOUNT_WORD_RE.search(t) or (_DISKON_RE.search(t) and not has_price):
        return "discount_badge"
    if has_price:
        return "price"
    if _BUNDLE_PLUS_RE.search(t) and not _VOLUME_UNIT_RE.search(t) and len(t) <= 14:
        return "bundle_badge"
    if _UNIT_RE.search(t) or _is_size_line(t):
        return "unit_label"
    return "text"

def _split_variant_price(text: str, box: Box) -> tuple[Box | None, Box | None]:
    """Split a variant line carrying its own price ("Sirih ... Rp17.900")."""
    match = _PRICE_RE.search(text)
    if match is None or match.start() == 0:
        return None, None
    prefix = re.sub(r"(?i)^rp\.?\s*", "", text[: match.start()].strip()).strip()
    if len(prefix) < 3:
        return None, None
    split_x = int(round(box[0] + (match.start() / max(1, len(text))) * (box[2] - box[0])))
    split_x = min(max(split_x, box[0] + 1), box[2] - 1)
    return (box[0], box[1], split_x, box[3]), (split_x, box[1], box[2], box[3])

def _merge_price_fragments(lines: Sequence[OcrLine]) -> list[OcrLine]:
    """Merge split price fragments like "Li22." + ".700" -> "Li22.700"."""
    items = [OcrLine(l.text, tuple(l.box), l.score) for l in lines]
    changed = True
    while changed:
        changed = False
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = items[i], items[j]
                ta, tb = _norm(a.text), _norm(b.text)
                if not (_PURE_FRAG_RE.match(ta) and _PURE_FRAG_RE.match(tb)):
                    continue
                if sum(ch.isdigit() for ch in ta + tb) < 3:
                    continue
                if a.box[0] > b.box[0]:
                    a, b = b, a
                    ta, tb = tb, ta
                ax1, ay1, ax2, ay2 = a.box
                bx1, by1, bx2, by2 = b.box
                ov_y = min(ay2, by2) - max(ay1, by1)
                if ov_y < 0.5 * min(ay2 - ay1, by2 - by1):
                    continue
                ov_x = min(ax2, bx2) - max(ax1, bx1)
                min_w = max(1, min(ax2 - ax1, bx2 - bx1))
                if ov_x > 0.75 * min_w:
                    continue
                if bx1 - ax2 > 0.6 * max(ay2 - ay1, by2 - by1):
                    continue
                text = ta[:-1] + tb if ta.endswith((".", ",", ":")) and tb.startswith((".", ",", ":")) else ta + tb
                clean = re.sub(r"(?i)^rp\.?\s*", "", text)
                clean = re.sub(r"(?i)^[a-z]{1,3}(?=\d)", "", clean)
                if not _NUM_PRICE_RE.match(clean):
                    continue
                box = (min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2))
                items = [x for k, x in enumerate(items) if k not in (i, j)]
                items.append(OcrLine(text, box, max(a.score, b.score)))
                changed = True
                break
            if changed:
                break
    return items

def _merge_badge_phrases(lines: Sequence[OcrLine], width: int, height: int) -> list[OcrLine]:
    """Merge split badge phrases: "2 Lebih Hemat", "Beli2 Gratis 1" fragments."""
    items = [OcrLine(l.text, tuple(l.box), l.score) for l in lines]
    # 1) "2 Lebih Hemat" / "36 Lebih Hemat" split over lines
    changed = True
    while changed:
        changed = False
        hemat_idx = None
        for i, l in enumerate(items):
            if re.fullmatch(r"(?i)hemat", _norm(l.text).strip(".,! ")):
                hemat_idx = i
                break
        if hemat_idx is None:
            break
        hb = items[hemat_idx].box
        group = [hemat_idx]
        for j, l in enumerate(items):
            if j == hemat_idx:
                continue
            t = _norm(l.text)
            if not re.search(r"(?i)(?:lebih|ebih)", t) and not re.fullmatch(r"\d+", t):
                continue
            if not re.fullmatch(r"(?i)\d*\s*(?:ebih|lebih|\d+)?", t):
                continue
            b = l.box
            ov_y = min(hb[3], b[3]) - max(hb[1], b[1])
            gap_y = max(hb[1], b[1]) - min(hb[3], b[3])
            gap_x = max(hb[0], b[0]) - min(hb[2], b[2])
            if ((ov_y >= 0.3 * min(hb[3] - hb[1], b[3] - b[1])
                 or gap_y <= 0.4 * max(hb[3] - hb[1], b[3] - b[1]))
                    and (gap_x <= 0.8 * max(hb[2] - hb[0], b[2] - b[0])
                         or min(hb[2], b[2]) - max(hb[0], b[0]) > 0)):
                group.append(j)
        if len(group) < 2:
            break
        sel = [items[k] for k in group]
        sel.sort(key=lambda l: (l.box[1], l.box[0]))
        text = " ".join(_norm(l.text) for l in sel)
        box = (min(l.box[0] for l in sel), min(l.box[1] for l in sel),
               max(l.box[2] for l in sel), max(l.box[3] for l in sel))
        items = [x for k, x in enumerate(items) if k not in group]
        items.append(OcrLine(text, box, max(l.score for l in sel)))
        changed = True
    # 2) "Beli2" + "Gratis" + "1" fragments
    changed = True
    while changed:
        changed = False
        cand = []
        for idx, l in enumerate(items):
            t = _norm(l.text)
            if not t or len(t) > 18:
                continue
            if _classify_text(t) in ("ignore", "currency", "price", "unit_label"):
                continue
            cand.append(idx)
        seed = None
        for idx in cand:
            t = _norm(items[idx].text)
            if _BUNDLE_RE.search(t) or _SINGLE_BELI_RE.search(t):
                seed = idx
                break
        if seed is None:
            continue
        comp = []
        stack = [seed]
        seen = {seed}
        while stack:
            cur = stack.pop()
            comp.append(cur)
            cb = items[cur].box
            ch = max(1, cb[3] - cb[1])
            for other in cand:
                if other in seen:
                    continue
                ob = items[other].box
                oh = max(1, ob[3] - ob[1])
                mh = max(ch, oh)
                gx = max(cb[0], ob[0]) - min(cb[2], ob[2])
                gy = max(cb[1], ob[1]) - min(cb[3], ob[3])
                if gx <= 0.5 * mh and gy <= 0.35 * mh:
                    seen.add(other)
                    stack.append(other)
        if len(comp) < 2 or len(comp) > 5:
            continue
        frags = [items[k] for k in comp]
        ordered = sorted(frags, key=lambda l: (l.box[1], l.box[0]))
        text = " ".join(_norm(l.text) for l in ordered)
        if _classify_text(text) != "bundle_badge":
            continue
        box = (min(l.box[0] for l in frags), min(l.box[1] for l in frags),
               max(l.box[2] for l in frags), max(l.box[3] for l in frags))
        items = [x for k, x in enumerate(items) if k not in comp]
        items.append(OcrLine(text, box, max(l.score for l in frags)))
        changed = True
    return items

def _merge_nearby(boxes: Iterable[Box], tolerance_factor: float = 0.8) -> list[Box]:
    merged: list[Box] = []
    for box in boxes:
        combined = False
        for index, other in enumerate(merged):
            tolerance = tolerance_factor * max(box[3] - box[1], other[3] - other[1], 8)
            if _gap_x(box, other) <= tolerance and _gap_y(box, other) <= tolerance:
                merged[index] = _union(other, box)
                combined = True
                break
        if not combined:
            merged.append(box)
    changed = True
    while changed:
        changed = False
        result: list[Box] = []
        for box in merged:
            placed = False
            for index, other in enumerate(result):
                tolerance = tolerance_factor * max(box[3] - box[1], other[3] - other[1], 8)
                if _gap_x(box, other) <= tolerance and _gap_y(box, other) <= tolerance:
                    result[index] = _union(other, box)
                    placed = True
                    changed = True
                    break
            if not placed:
                result.append(box)
        merged = result
    return merged

def _cluster_text_lines(
    lines: Sequence[tuple[str, Box, str]],
    gap_factor: float = _GAP_FACTOR,
    height_ratio: float = _HEIGHT_RATIO,
    overlap_frac: float = _OVERLAP_FRAC,
) -> list[dict]:
    """Cluster text lines (text, box, tag) by proximity and compatible heights."""
    clusters: list[dict] = []
    for text, box, tag in sorted(lines, key=lambda item: (item[1][1], item[1][0])):
        placed = False
        line_height = max(box[3] - box[1], 1)
        for cluster in clusters:
            current: Box = cluster["box"]
            heights = sorted(cluster["heights"])
            median_height = heights[len(heights) // 2]
            if max(line_height, median_height) > height_ratio * min(line_height, median_height):
                continue
            overlap_x = min(box[2], current[2]) - max(box[0], current[0])
            min_width = max(1, min(box[2] - box[0], current[2] - current[0]))
            gap_y = max(box[1], current[1]) - min(box[3], current[3])
            if gap_y <= gap_factor * max(line_height, median_height) and overlap_x >= overlap_frac * min_width:
                cluster["box"] = _union(current, box)
                cluster["texts"].append(text)
                cluster["tags"].append(tag)
                cluster["heights"].append(line_height)
                placed = True
                break
        if not placed:
            clusters.append({"box": box, "texts": [text], "tags": [tag], "heights": [line_height]})
    return clusters

def heuristic_elements(lines: Sequence[OcrLine], width: int, height: int) -> list[tuple[int, int, int, int, int]]:
    """Turn OCR lines into draft (class_id, x1, y1, x2, y2) elements for one card crop."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        return []

    work = _merge_price_fragments(lines)
    work = _merge_badge_phrases(work, width, height)

    badges: dict[str, list[Box]] = {"discount_badge": [], "promo_badge": [], "bundle_badge": []}
    promo_amounts: list[Box] = []
    prices: list[tuple[Box, str]] = []
    currency_boxes: list[Box] = []
    units: list[tuple[Box, str]] = []
    text_lines: list[tuple[str, Box, str]] = []

    for line in work:
        box = schema.clamp_box(line.box, width, height)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        norm = _norm(line.text)
        kind = _classify_text(line.text)
        if kind == "text" and re.fullmatch(r"\d{3}", norm) and box[0] >= 0.6 * width and box[1] <= 0.3 * height:
            kind = "price"
        if kind == "ignore":
            continue
        if kind == "currency":
            currency_boxes.append(box)
        elif kind == "promo_badge" and _PROMO_AMOUNT_RE.search(norm):
            promo_amounts.append(box)
        elif kind in badges:
            badges[kind].append(box)
        elif kind == "price":
            unit_box, price_box = _split_variant_price(norm, box)
            if price_box is not None and unit_box is not None:
                units.append((unit_box, "variant"))
                prices.append((price_box, line.text))
                text_lines.append((norm, box, "unit"))
            else:
                prices.append((box, line.text))
        elif kind == "unit_label":
            unit_box, price_box = _split_variant_price(norm, box)
            if price_box is not None and unit_box is not None:
                units.append((unit_box, "variant"))
                prices.append((price_box, line.text))
            else:
                tag = "code" if _SIZE_CODE_RE.match(norm) else "size"
                units.append((box, tag))
            text_lines.append((norm, box, "unit"))
        elif kind == "text":
            text_lines.append((norm, box, "text"))

    elements: list[tuple[int, int, int, int, int]] = []

    # Attach standalone "Rp" markers to adjacent price with best vertical overlap.
    price_boxes = [box for box, _text in prices]
    for currency in currency_boxes:
        best_index = None
        best_key = None
        for index, price_box in enumerate(price_boxes):
            scale = max(currency[3] - currency[1], price_box[3] - price_box[1], 1)
            if _gap_x(currency, price_box) > 1.5 * scale or _gap_y(currency, price_box) > 0.8 * scale:
                continue
            overlap_y = min(currency[3], price_box[3]) - max(currency[1], price_box[1])
            ratio = overlap_y / max(1, currency[3] - currency[1])
            gap_x_pos = max(0, _gap_x(currency, price_box))
            center_currency = ((currency[0] + currency[2]) / 2, (currency[1] + currency[3]) / 2)
            center_price = ((price_box[0] + price_box[2]) / 2, (price_box[1] + price_box[3]) / 2)
            distance = (center_currency[0] - center_price[0]) ** 2 + (center_currency[1] - center_price[1]) ** 2
            key = (ratio, -gap_x_pos, -distance)
            if best_key is None or key > best_key:
                best_key, best_index = key, index
        if best_index is not None:
            price_boxes[best_index] = _union(price_boxes[best_index], currency)

    # A promo-amount badge header ("EXTRA DISKON") keeps its adjacent nominal inside the badge.
    remaining_prices: list[Box] = []
    for price_box in price_boxes:
        absorbed = False
        for index, badge_box in enumerate(promo_amounts):
            gap_y = _gap_y(price_box, badge_box)
            tolerance = 0.8 * max(price_box[3] - price_box[1], badge_box[3] - badge_box[1], 8)
            overlap_x = min(price_box[2], badge_box[2]) - max(price_box[0], badge_box[0])
            min_width = max(1, min(price_box[2] - price_box[0], badge_box[2] - badge_box[0]))
            if gap_y <= tolerance and overlap_x >= 0.3 * min_width:
                promo_amounts[index] = _union(badge_box, price_box)
                absorbed = True
                break
        if not absorbed:
            remaining_prices.append(price_box)
    price_boxes = remaining_prices
    badges["promo_badge"].extend(promo_amounts)

    normal_indices: set[int] = set()
    if len(price_boxes) >= 2:
        for index, box in enumerate(price_boxes):
            own_height = box[3] - box[1]
            own_center = (box[1] + box[3]) / 2
            for other_index, other in enumerate(price_boxes):
                if index == other_index:
                    continue
                other_height = other[3] - other[1]
                other_center = (other[1] + other[3]) / 2
                overlap_x = min(box[2], other[2]) - max(box[0], other[0])
                min_width = max(1, min(box[2] - box[0], other[2] - other[0]))
                if overlap_x < 0.25 * min_width or own_center >= other_center:
                    continue
                if other_height > own_height and own_height <= 0.75 * other_height:
                    normal_indices.add(index)
                    break
                gap_y = max(box[1], other[1]) - min(box[3], other[3])
                if (gap_y <= 0.6 * max(own_height, other_height) and own_height <= 1.3 * other_height
                        and own_center < other_center - 0.3 * own_height):
                    normal_indices.add(index)
                    break
    for index, box in enumerate(price_boxes):
        kind = "normal_price" if index in normal_indices else "promo_price"
        elements.append((CLASS_IDS[kind], box[0], box[1], box[2], box[3]))

    for kind, boxes in badges.items():
        for box in _merge_nearby(boxes):
            elements.append((CLASS_IDS[kind], box[0], box[1], box[2], box[3]))

    clusters = _cluster_text_lines(text_lines)

    def _badge_cluster_kind(cluster: dict) -> str | None:
        b = cluster["box"]
        joined = " ".join(cluster["texts"])
        if not (b[0] >= 0.5 * width and b[1] < 0.35 * height
                and b[2] - b[0] <= 0.55 * width and b[3] - b[1] <= 0.32 * height):
            return None
        kind = _classify_text(joined)
        if kind in ("promo_badge", "discount_badge", "bundle_badge"):
            if kind == "discount_badge" and len(joined) > 16 and not _BADGE_PCT_WORDS.search(joined):
                return None
            return kind
        if all(tag == "unit" for tag in cluster["tags"]):
            return None
        if _is_size_line(joined) or _UNIT_RE.search(joined) or _PRICE_RE.search(joined):
            return None
        bw = b[2] - b[0]
        bh = b[3] - b[1]
        if (0.06 * height <= bh <= 0.18 * height and 0.15 * width <= bw <= 0.33 * width
                and b[1] <= 0.25 * height and 7 <= len(joined) <= 20
                and len(joined.split()) <= 4):
            return "promo_badge"
        if re.search(r"\d", joined) and len(joined) <= 20 and len(joined.split()) <= 4:
            return "bundle_badge"
        return None

    badge_clusters: dict[int, str] = {}
    for cluster in clusters:
        kind = _badge_cluster_kind(cluster)
        if kind:
            badge_clusters[id(cluster)] = kind

    # topgate product_name picker: prefer top-left over bottom packaging/fine print.
    name_candidates = [
        c for c in clusters
        if id(c) not in badge_clusters and not all(tag == "unit" for tag in c["tags"])
    ]
    chosen = None
    if name_candidates:
        lens = {id(c): len("".join(c["texts"])) for c in name_candidates}
        mx = max(lens.values())
        tops = [
            c for c in name_candidates
            if c["box"][1] < 0.35 * height and c["box"][0] < 0.5 * width
            and lens[id(c)] >= max(8, 0.7 * mx)
        ]
        pool = tops if tops else name_candidates
        chosen = max(pool, key=lambda c: (lens[id(c)], -c["box"][1], -c["box"][0]))
        box = chosen["box"]
        elements.append((CLASS_IDS["product_name"], box[0], box[1], box[2], box[3]))

    for cluster in clusters:
        kind = badge_clusters.get(id(cluster))
        if kind:
            box = cluster["box"]
            elements.append((CLASS_IDS[kind], box[0], box[1], box[2], box[3]))

    emitted_units: list[Box] = []
    for box, tag in units:
        if tag in ("variant", "code"):
            emitted_units.append(box)
            continue
        y_frac = box[1] / max(1, height)
        inside_name = chosen is not None and (
            box[0] >= chosen["box"][0] - 4 and box[2] <= chosen["box"][2] + 4
            and box[1] >= chosen["box"][1] - 4 and box[3] <= chosen["box"][3] + 4
        )
        # Suppress mid-card packaging size labels unless nested inside the chosen name block.
        if 0.25 <= y_frac <= 0.6 and not inside_name:
            continue
        emitted_units.append(box)
    for box in _merge_nearby(emitted_units):
        elements.append((CLASS_IDS["unit_label"], box[0], box[1], box[2], box[3]))

    return sorted(elements, key=lambda item: (item[2], item[1], item[0]))

def _load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()

def prelabel_image(image_bgr: np.ndarray, ocr_lines: OcrLinesFunc) -> list[tuple[int, float, float, float, float]]:
    height, width = image_bgr.shape[:2]
    elements = heuristic_elements(ocr_lines(image_bgr), width, height)
    return [
        schema.box_to_yolo((x1, y1, x2, y2), width, height, class_id)
        for class_id, x1, y1, x2, y2 in elements
    ]

class RapidOCRLines:
    """Lazy RapidOCR adapter returning (text, box, score) line records."""

    def __init__(self) -> None:
        self._engine = None

    def _load(self):
        if self._engine is None:
            from rapidocr import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def __call__(self, image_bgr: np.ndarray) -> list[OcrLine]:
        engine = self._load()
        if isinstance(image_bgr, np.ndarray) and image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
            source = np.asarray(image_bgr[:, :, ::-1])
        else:
            source = image_bgr
        result = engine(source)
        texts = getattr(result, "txts", None) or []
        scores = getattr(result, "scores", None) or []
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        lines: list[OcrLine] = []
        for index, raw_text in enumerate(texts):
            text = str(raw_text or "").strip()
            if not text:
                continue
            polygon = np.asarray(boxes[index], dtype=float).reshape(-1, 2)
            x1, y1 = polygon.min(axis=0)
            x2, y2 = polygon.max(axis=0)
            score = float(scores[index]) if index < len(scores) else 1.0
            lines.append(
                OcrLine(text, (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))), score)
            )
        return lines

def write_prelabels(
    images_dir: Path,
    out_labels_dir: Path,
    ocr_lines: OcrLinesFunc,
    *,
    image_paths: Sequence[Path] | None = None,
) -> dict[str, int]:
    """Run OCR + heuristics on each image and write draft YOLO labels."""
    images_dir = Path(images_dir)
    out_labels_dir = Path(out_labels_dir)
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    if image_paths is None:
        paths = sorted(
            path for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ) if images_dir.exists() else []
    else:
        paths = [Path(path) for path in image_paths]
    counts: Counter[str] = Counter()
    total_boxes = 0
    for path in paths:
        image = _load_bgr(path)
        rows = prelabel_image(image, ocr_lines)
        schema.save_yolo_labels(out_labels_dir / f"{path.stem}.txt", rows)
        total_boxes += len(rows)
        for row in rows:
            counts[schema.STAGE2_CLASSES[int(row[0])]] += 1
    summary = {"images": len(paths), "boxes": total_boxes}
    for name in schema.STAGE2_CLASSES:
        summary[f"n_{name}"] = int(counts.get(name, 0))
    return summary

_WORKER_OCR: RapidOCRLines | None = None

def _init_worker() -> None:
    global _WORKER_OCR
    _WORKER_OCR = RapidOCRLines()

def _worker_prelabel(path_text: str) -> tuple[str, list[tuple[int, float, float, float, float]]]:
    global _WORKER_OCR
    if _WORKER_OCR is None:
        _WORKER_OCR = RapidOCRLines()
    path = Path(path_text)
    image = _load_bgr(path)
    return path.stem, prelabel_image(image, _WORKER_OCR)

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true", help="Timpa label prelabel yang sudah ada")
    args = parser.parse_args(argv)

    paths = sorted(
        path for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ) if args.images.exists() else []
    if not paths:
        print(f"Tidak ada gambar di {args.images}")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    pending: list[Path] = []
    skipped = 0
    for path in paths:
        label_path = args.out / f"{path.stem}.txt"
        if not args.force and label_path.exists() and label_path.read_text(encoding="utf-8").strip():
            skipped += 1
            continue
        pending.append(path)
    print(f"Prelabel: {len(pending)} gambar diproses, {skipped} dilewati (sudah ada label), workers={args.workers}")
    started = time.time()
    counts: Counter[str] = Counter()
    total_boxes = 0
    if args.workers <= 1:
        summary = write_prelabels(args.images, args.out, RapidOCRLines(), image_paths=pending)
        total_boxes = summary["boxes"]
        for name in schema.STAGE2_CLASSES:
            counts[name] = summary[f"n_{name}"]
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            for stem, rows in pool.map(_worker_prelabel, [str(path) for path in pending], chunksize=1):
                schema.save_yolo_labels(args.out / f"{stem}.txt", rows)
                total_boxes += len(rows)
                for row in rows:
                    counts[schema.STAGE2_CLASSES[int(row[0])]] += 1
                done += 1
                if done % 25 == 0 or done == len(pending):
                    print(f"  progress {done}/{len(pending)} ({time.time() - started:.0f}s)")
    print(f"Selesai: {len(pending)} gambar, {total_boxes} box prelabel dalam {time.time() - started:.0f}s")
    print("Per kelas: " + ", ".join(f"{name}={counts.get(name, 0)}" for name in schema.STAGE2_CLASSES))
    print(f"Output: {args.out}")
    return 0

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
