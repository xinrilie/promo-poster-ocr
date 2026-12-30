"""Two-stage hierarchical layout detection plus OCR for retail promo posters.

Stage 1 detects product cards (and optional header/footer regions) on the full poster.
Stage 2 detects semantic elements inside each card crop.
OCR runs only on text-bearing elements, so product and price text stays tied to its
card without proximity heuristics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import schema


@dataclass(frozen=True)
class Detection:
    class_name: str
    box: tuple[int, int, int, int]
    confidence: float = 1.0


Detector = Callable[[np.ndarray], Sequence[Detection]]
OcrFunc = Callable[[np.ndarray], str]

_PRICE_TOKEN_RE = re.compile(r"[0-9OolIS|][0-9OolIS|.,]*")
_NUMBER_RE = re.compile(r"\d[\d.,]*\d|\d")
_DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5"})
_SPACE_IN_NUMBER_RE = re.compile(r"(?<=[\d.,])\s+(?=[\d.,])")
_PERCENT_AFTER_RE = re.compile(r"\s*%")


def _normalize_price_text(text: str) -> str:
    def fix_token(match: re.Match[str]) -> str:
        token = match.group(0)
        if not any(ch.isdigit() for ch in token):
            return token
        return token.translate(_DIGIT_FIXES)

    fixed = _PRICE_TOKEN_RE.sub(fix_token, str(text))
    return _SPACE_IN_NUMBER_RE.sub("", fixed)


def _parse_amount(token: str) -> int | None:
    token = token.strip(".,")
    if not token:
        return None
    if "," in token:
        token = token.split(",", 1)[0]
    parts = []
    for index, part in enumerate(token.split(".")):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            continue
        if index > 0 and len(digits) > 3:
            digits = digits[:3]
        parts.append(digits)
    if not parts:
        return None
    return int("".join(parts))


def parse_rupiah(text: str | None) -> int | None:
    """Parse the first Indonesian rupiah-like amount, ignoring percentages.

    Tolerates OCR noise: split separators ("Rp 26 .500"), stray spaces inside a
    number, common character confusions (O/l/S), and an extra trailing digit in
    a thousands group.
    """
    if not text:
        return None
    normalized = _normalize_price_text(text)
    for match in _NUMBER_RE.finditer(normalized):
        if _PERCENT_AFTER_RE.match(normalized, match.end()):
            continue
        amount = _parse_amount(match.group(0))
        if amount is not None:
            return amount
    return None


def _analyze_card(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    card_confidence: float,
    stage2_detect: Detector,
    ocr_text: OcrFunc,
    min_element_confidence: float,
) -> dict:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    crop_height, crop_width = crop.shape[:2]
    fields: dict[str, list[str]] = {name: [] for name in schema.OCR_CLASSES}
    elements = []
    detections = sorted(
        (d for d in stage2_detect(crop) if d.class_name in schema.STAGE2_CLASSES),
        key=lambda detection: (detection.box[1], detection.box[0]),
    )
    for detection in detections:
        if detection.confidence < min_element_confidence:
            continue
        element_box = schema.clamp_box(detection.box, crop_width, crop_height)
        if element_box[2] <= element_box[0] or element_box[3] <= element_box[1]:
            continue
        text = None
        if detection.class_name in schema.OCR_CLASSES:
            ex1, ey1, ex2, ey2 = element_box
            clip = crop[ey1:ey2, ex1:ex2]
            text_for = getattr(ocr_text, "text_for", None)
            if callable(text_for):
                text = str(text_for(clip, detection.class_name) or "").strip()
            else:
                text = str(ocr_text(clip) or "").strip()
            if text:
                fields[detection.class_name].append(text)
        elements.append({
            "class_name": detection.class_name,
            "box": list(element_box),
            "confidence": round(float(detection.confidence), 4),
            "text": text,
        })
    return {
        "card_box": list(box),
        "card_confidence": round(float(card_confidence), 4),
        "elements": elements,
        "fields": fields,
    }


def analyze_poster(
    image: np.ndarray,
    stage1_detect: Detector,
    stage2_detect: Detector,
    ocr_text: OcrFunc,
    *,
    min_card_confidence: float = 0.0,
    min_element_confidence: float = 0.0,
) -> dict:
    """Run hierarchical layout detection and OCR on one poster image.

    The poster and crops use OpenCV-style BGR numpy arrays. Detections from
    stage 1 use full-poster pixel coordinates; detections from stage 2 use
    card-crop pixel coordinates.
    """
    if image is None or getattr(image, "ndim", 0) < 2:
        raise ValueError("Gambar poster tidak valid")
    height, width = image.shape[:2]
    cards = []
    headers = []
    footers = []
    stage1 = sorted(stage1_detect(image), key=lambda detection: (detection.box[1], detection.box[0]))
    for detection in stage1:
        if detection.class_name not in schema.STAGE1_CLASSES:
            continue
        if detection.confidence < min_card_confidence:
            continue
        box = schema.clamp_box(detection.box, width, height)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if detection.class_name == "product_card":
            cards.append(
                _analyze_card(
                    image, box, detection.confidence, stage2_detect, ocr_text, min_element_confidence
                )
            )
        else:
            record = {"box": list(box), "confidence": round(float(detection.confidence), 4)}
            if detection.class_name == "header_banner":
                headers.append(record)
            else:
                footers.append(record)
    cards.sort(key=lambda card: (card["card_box"][1], card["card_box"][0]))
    return {"cards": cards, "headers": headers, "footers": footers}


LEGACY_CLASS_ALIASES = {"promo_card": "product_card"}


class UltralyticsDetector:
    """Lazy Ultralytics YOLO adapter exposing the same call shape as test doubles."""

    def __init__(
        self,
        weights_path: str | Path,
        stage: str,
        *,
        imgsz: int = 1280,
        conf: float = 0.25,
        iou: float = 0.5,
        device: str | None = None,
        aliases: dict[str, str] | None = None,
    ) -> None:
        self.classes = schema.stage_classes(stage)
        self.aliases = dict(LEGACY_CLASS_ALIASES)
        if aliases:
            self.aliases.update(aliases)
        self.weights_path = str(weights_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.weights_path)
        return self._model

    def __call__(self, image: np.ndarray) -> list[Detection]:
        model = self._load()
        kwargs = {"imgsz": self.imgsz, "conf": self.conf, "iou": self.iou, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device
        result = model.predict(source=image, **kwargs)[0]
        detections: list[Detection] = []
        if result.boxes is None:
            return detections
        names = result.names or {}
        for box in result.boxes:
            class_id = int(box.cls.item())
            raw_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
            name = self.aliases.get(raw_name, raw_name)
            if name not in self.classes:
                continue
            x1, y1, x2, y2 = (int(round(value)) for value in box.xyxy[0].tolist())
            detections.append(Detection(name, (x1, y1, x2, y2), float(box.conf.item())))
        return detections


class RapidOCRText:
    """Lazy RapidOCR adapter that joins recognized text fragments in one crop."""

    PRICE_CLASSES = frozenset({"normal_price", "promo_price"})
    MULTILINE_CLASSES = frozenset({"product_name", "unit_label", "discount_badge"})
    MULTILINE_BADGE_CLASSES = frozenset({"promo_badge", "bundle_badge"})
    _TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")

    def __init__(self) -> None:
        self._engine = None

    def _load(self):
        if self._engine is None:
            from rapidocr import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    @staticmethod
    def _to_image(crop):
        from PIL import Image

        if isinstance(crop, np.ndarray):
            if crop.ndim == 3 and crop.shape[2] == 3:
                return Image.fromarray(crop[:, :, ::-1])
            return Image.fromarray(crop)
        return crop

    def _run(self, image, *, rec_only: bool) -> str:
        engine = self._load()
        if rec_only:
            result = engine(image, use_det=False, use_cls=False, use_rec=True)
        else:
            result = engine(image, use_det=True, use_cls=True, use_rec=True)
        texts = getattr(result, "txts", None) or []
        boxes = getattr(result, "boxes", None)
        fragments = [
            (str(text).strip(), index)
            for index, text in enumerate(texts)
            if str(text or "").strip()
        ]
        if boxes is not None and len(boxes) == len(texts):
            ordered = []
            for text, index in fragments:
                points = np.asarray(boxes[index], dtype=float)
                top_y = float(points[:, 1].min())
                left_x = float(points[:, 0].min())
                ordered.append((round(top_y, 1), round(left_x, 1), text))
            ordered.sort(key=lambda item: (item[0], item[1]))
            return " ".join(item[2] for item in ordered)
        return " ".join(text for text, _ in fragments)

    @classmethod
    def _token_count(cls, text: str) -> int:
        return len(cls._TOKEN_RE.findall(text))

    def text_for(self, crop, class_name: str | None = None) -> str:
        image = self._to_image(crop)
        if class_name in self.MULTILINE_BADGE_CLASSES:
            rec_text = self._run(image, rec_only=True)
            if self._token_count(rec_text) >= 2:
                return rec_text
            full_text = self._run(image, rec_only=False)
            if self._token_count(full_text) > self._token_count(rec_text):
                return full_text
            return rec_text or full_text
        rec_first = class_name in self.PRICE_CLASSES
        text = self._run(image, rec_only=rec_first)
        if text:
            return text
        return self._run(image, rec_only=not rec_first)

    def __call__(self, crop) -> str:
        return self._run(self._to_image(crop), rec_only=False)
