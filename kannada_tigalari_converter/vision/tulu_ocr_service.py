"""
kannada_tigalari_converter.vision.tulu_ocr_service
==================================================
Optical Character Recognition (OCR) supporting:
1. Printed Kannada & English extraction via Tesseract (`kan+eng`)
2. Font-grounded Unicode 16.0 Tigalari Glyph OCR (`extract_tigalari_from_image`)
   using template matching derived from the embedded Mallige Unicode TTF.
3. Cultural / regional named-entity extraction and automatic Tigalari translation.
"""

from __future__ import annotations

import base64
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

try:
    import pytesseract
    _HAS_PYTESSERACT = True
except ImportError:
    _HAS_PYTESSERACT = False

from ..core import detect_script, kannada_to_latin, kannada_to_tigalari, tigalari_to_kannada
from ..core.kannada_tigalari import TIGALARI_TO_KANNADA
from ..core.paths import WEB_DIR
from ..nlp.sentence_translator import FullSentenceTranslator

# Historical & Cultural Tulu Named Entities
TULU_CULTURAL_KEYWORDS = [
    "ಮಂಜುನಾಥ", "ಕದ್ರಿ", "ಪಂಜುರ್ಲಿ", "ಗುಳಿಗ", "ಬಬ್ಬುಸ್ವಾಮಿ", "ಕೊರಗಜ್ಜ", "ಜಾರಂದಾಯ",
    "ಕುಡ್ಲ", "ಉಡುಪಿ", "ಕಾಸರಗೋಡು", "ಮಂಗಳೂರು", "ಕಾರ್ಕಳ", "ಪುತ್ತೂರು", "ಬಂಟ್ವಾಳ", "ಬೆಳ್ತಂಗಡಿ",
    "ತುಳುನಾಡು", "ಆಲಿ ಕಟ್ಟು", "ನೇಮ", "ಕೋಲ", "ಕಂಬಳ"
]

_TIGALARI_TEMPLATE_BANK: Optional[Dict[str, np.ndarray]] = None


def preprocess_document_image(image: Image.Image) -> Image.Image:
    """Enhance contrast and sharpness for manuscript and camera OCR."""
    gray = image.convert("L")
    enhanced = ImageEnhance.Contrast(gray).enhance(1.8)
    return enhanced.filter(ImageFilter.SHARPEN)


def load_image(image_input: Union[str, bytes, Image.Image]) -> Image.Image:
    """Load an image from filepath, raw bytes, base64 data string, or PIL Image."""
    if isinstance(image_input, Image.Image):
        return image_input

    if isinstance(image_input, str):
        if image_input.startswith("data:image"):
            _, encoded = image_input.split(",", 1)
            return Image.open(io.BytesIO(base64.b64decode(encoded)))
        if len(image_input) > 200 and not image_input.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff")):
            try:
                return Image.open(io.BytesIO(base64.b64decode(image_input)))
            except Exception:
                pass
        return Image.open(image_input)

    if isinstance(image_input, bytes):
        return Image.open(io.BytesIO(image_input))

    raise ValueError("Unsupported image input type. Provide filepath, bytes, or PIL.Image.")


def _crop_and_normalize_glyph(arr_inv: np.ndarray, size: int = 28) -> Optional[np.ndarray]:
    """Crop tight ink bounding box from inverted grayscale array (ink > 0) and normalize to zero-mean unit L2."""
    ys, xs = np.where(arr_inv > 0.22)
    if len(xs) < 4:
        return None
    crop = arr_inv[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    pil_crop = Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8))
    # Preserve aspect ratio onto centered size x size canvas
    cw, ch = pil_crop.size
    scale = (size - 4) / float(max(cw, ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = pil_crop.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    vec = np.asarray(canvas, dtype=np.float32).reshape(-1) / 255.0
    vec = vec - vec.mean()
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else None


def _get_tigalari_template_bank() -> Dict[str, np.ndarray]:
    """Build normalized Unicode 16.0 Tigalari glyph templates directly from bundled Mallige TTF."""
    global _TIGALARI_TEMPLATE_BANK
    if _TIGALARI_TEMPLATE_BANK is not None:
        return _TIGALARI_TEMPLATE_BANK

    font_path = os.path.join(WEB_DIR, "fonts", "Mallige_Unicode_v2.ttf")
    if not os.path.isfile(font_path):
        _TIGALARI_TEMPLATE_BANK = {}
        return _TIGALARI_TEMPLATE_BANK

    font = ImageFont.truetype(font_path, 48)
    bank: Dict[str, np.ndarray] = {}
    # All base Tigalari characters, independent vowels, consonants, digits & signs
    chars = sorted(set(ch for ch in TIGALARI_TO_KANNADA.keys() if 0x11380 <= ord(ch) <= 0x113FF))
    for ch in chars:
        img = Image.new("L", (96, 96), 255)
        draw = ImageDraw.Draw(img)
        draw.text((24, 16), ch, font=font, fill=0)
        arr = (255.0 - np.asarray(img, dtype=np.float32)) / 255.0
        vec = _crop_and_normalize_glyph(arr)
        if vec is not None:
            bank[ch] = vec

    _TIGALARI_TEMPLATE_BANK = bank
    return _TIGALARI_TEMPLATE_BANK


def extract_tigalari_from_image(image_input: Union[str, bytes, Image.Image], min_similarity: float = 0.52) -> str:
    """
    Recognize rendered or printed Unicode 16.0 Tigalari glyphs from an image using
    line/character projection segmentation + TTF-rendered cosine template matching.
    """
    bank = _get_tigalari_template_bank()
    if not bank:
        return ""

    templates = list(bank.items())
    tmpl_chars = [c for c, _ in templates]
    tmpl_matrix = np.stack([v for _, v in templates], axis=0)  # (N, 784)

    gray = preprocess_document_image(load_image(image_input))
    arr = (255.0 - np.asarray(gray, dtype=np.float32)) / 255.0

    # Segment horizontal lines
    row_ink = (arr > 0.22).sum(axis=1)
    line_ranges: List[Tuple[int, int]] = []
    in_line = False
    start_r = 0
    for r, cnt in enumerate(row_ink):
        if cnt > 1 and not in_line:
            in_line = True
            start_r = r
        elif cnt <= 1 and in_line:
            in_line = False
            if r - start_r >= 5:
                line_ranges.append((start_r, r))
    if in_line and len(row_ink) - start_r >= 5:
        line_ranges.append((start_r, len(row_ink)))

    output_lines: List[str] = []
    for r0, r1 in line_ranges:
        line_arr = arr[r0:r1, :]
        col_ink = (line_arr > 0.22).sum(axis=0)
        spans: List[Tuple[int, int]] = []
        in_col = False
        start_c = 0
        for c, cnt in enumerate(col_ink):
            if cnt > 0 and not in_col:
                in_col = True
                start_c = c
            elif cnt == 0 and in_col:
                in_col = False
                if c - start_c >= 2:
                    spans.append((start_c, c))
        if in_col and len(col_ink) - start_c >= 2:
            spans.append((start_c, len(col_ink)))

        if not spans:
            continue

        widths = [c1 - c0 for c0, c1 in spans]
        median_w = float(np.median(widths)) if widths else 12.0
        space_thresh = max(8.0, median_w * 0.55)

        line_chars: List[str] = []
        prev_end: Optional[int] = None
        for c0, c1 in spans:
            if prev_end is not None and (c0 - prev_end) > space_thresh:
                line_chars.append(" ")
            prev_end = c1

            glyph_vec = _crop_and_normalize_glyph(line_arr[:, c0:c1])
            if glyph_vec is None:
                continue
            sims = tmpl_matrix @ glyph_vec
            best_idx = int(np.argmax(sims))
            if float(sims[best_idx]) >= min_similarity:
                line_chars.append(tmpl_chars[best_idx])
        if line_chars:
            output_lines.append("".join(line_chars).strip())

    return "\n".join(output_lines)


def extract_text_from_image(
    image_input: Union[str, bytes, Image.Image],
    lang: str = "kan+eng",
    preprocess: bool = True
) -> str:
    """Extract raw text via Tigalari glyph OCR (when lang='tigalari') or Tesseract OCR (`kan+eng`)."""
    img = load_image(image_input)
    if lang.lower() in ("tigalari", "tcy_tglr", "tigalari+kan"):
        tig_text = extract_tigalari_from_image(img)
        if tig_text:
            return tig_text

    if preprocess:
        img = preprocess_document_image(img)

    if _HAS_PYTESSERACT:
        try:
            text = pytesseract.image_to_string(img, lang=lang if lang != "tigalari" else "kan+eng")
            if text.strip():
                return text.strip()
        except Exception:
            try:
                text = pytesseract.image_to_string(img, lang="eng")
                if text.strip():
                    return text.strip()
            except Exception:
                pass

    return ""


def extract_entities_from_text(text: str) -> Dict[str, List[str]]:
    """Extract dates, amounts, contact info, and Tulu cultural/regional entities."""
    emails = list(set(re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)))
    phones = list(set(re.findall(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text)))
    amounts = list(set(re.findall(r"[\$€£₹]\s?[\d,]+(?:\.\d{2})?", text)))
    dates = list(set(re.findall(r"\b(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})\b", text)))
    saka_matches = list(set(re.findall(r"(?:ಶಕ|ಶಾಲಿವಾಹನ|Saka)\s*[\d೧-೯]+", text, re.IGNORECASE)))
    found_cultural = [term for term in TULU_CULTURAL_KEYWORDS if term in text]

    return {
        "emails": emails,
        "phone_numbers": phones,
        "monetary_amounts": amounts,
        "dates": dates,
        "historical_eras": saka_matches,
        "tulu_cultural_entities": found_cultural,
    }


def ocr_and_translate_document(
    image_input: Union[str, bytes, Image.Image],
    lang: str = "kan+eng",
    source_lang: Optional[str] = None
) -> Dict[str, Any]:
    """End-to-end OCR pipeline supporting Kannada, English, and Unicode 16.0 Tigalari scans."""
    img = load_image(image_input)
    w, h = img.size
    img_format = img.format or "UNKNOWN"

    raw_text = extract_text_from_image(img, lang=lang, preprocess=True)
    if not raw_text and lang != "tigalari":
        raw_text = extract_tigalari_from_image(img)

    entities = extract_entities_from_text(raw_text)
    script = detect_script(raw_text) if raw_text else "latin"

    translator = FullSentenceTranslator()
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    translated_lines: List[Dict[str, Any]] = []
    for line in lines:
        kan_line = tigalari_to_kannada(line) if detect_script(line) == "tigalari" else line
        tr = translator.translate(kan_line, source_lang=source_lang)
        translated_lines.append({
            "source_text": line,
            "source_lang": tr.source_lang,
            "translated_text": tr.translated_text,
            "tulu_kannada": tr.tulu_kannada,
            "tulu_tigalari": tr.tulu_tigalari,
            "confidence": tr.confidence,
        })

    if script == "tigalari":
        kan_full = tigalari_to_kannada(raw_text)
        tigalari_full = raw_text
        latin_full = kannada_to_latin(kan_full)
    elif script == "kannada":
        tigalari_full = kannada_to_tigalari(raw_text)
        latin_full = kannada_to_latin(raw_text)
    else:
        tigalari_full = ""
        latin_full = raw_text

    return {
        "dimensions": {"width": w, "height": h, "format": img_format},
        "raw_text": raw_text,
        "script": script,
        "transliterations": {
            "tigalari": tigalari_full,
            "latin": latin_full,
        },
        "entities": entities,
        "translations": translated_lines,
        "line_count": len(lines),
    }
