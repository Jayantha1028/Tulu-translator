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
from ..core.observability import (
    CAPABILITY_DEPENDENCY_MISSING,
    CAPABILITY_ERROR,
    CAPABILITY_OCR_FALLBACK_USED,
    CAPABILITY_READY,
    record_service_event,
)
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
    """Flatten uneven illumination, normalize contrast, and sharpen for scanned/camera OCR."""
    gray = image.convert("L")
    w, h = gray.size
    small = gray.resize((max(16, w // 4), max(16, h // 4)), Image.Resampling.BILINEAR)
    bg_small = small.filter(ImageFilter.MaxFilter(size=9)).filter(ImageFilter.GaussianBlur(radius=6))
    bg = bg_small.resize((w, h), Image.Resampling.BILINEAR)

    arr = np.asarray(gray, dtype=np.float32)
    bg_arr = np.maximum(np.asarray(bg, dtype=np.float32), 24.0)
    flat = np.clip((arr / bg_arr) * 255.0, 0.0, 255.0).astype(np.uint8)
    out = Image.fromarray(flat)
    out = ImageEnhance.Contrast(out).enhance(1.5)
    return out.filter(ImageFilter.SHARPEN)


def _adaptive_ink_mask(arr: np.ndarray) -> np.ndarray:
    """Compute speckle-filtered foreground ink mask using MAD noise gating and Otsu threshold."""
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    noise_floor = med + max(0.18, 5.5 * mad)

    hist, _ = np.histogram(np.clip(arr * 255.0, 0, 255).astype(np.uint8), bins=256, range=(0, 256))
    total = arr.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b, w_b, max_var, best_t = 0.0, 0.0, -1.0, 90
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > max_var:
            max_var, best_t = between, t

    thresh = max(float(best_t) / 255.0, noise_floor, 0.24)
    raw_mask = arr > thresh
    padded = np.pad(raw_mask.astype(np.uint8), 1, mode="constant")
    nbr_sum = (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    )
    return raw_mask & (nbr_sum >= 2)


def _deskew_grayscale_image(gray: Image.Image) -> Image.Image:
    """Estimate and correct small scan tilt (-6 to +6 deg) using row-projection variance."""
    w, h = gray.size
    scale = min(1.0, 320.0 / max(w, h))
    small = gray if scale >= 0.99 else gray.resize((max(32, int(w * scale)), max(32, int(h * scale))))
    best_angle, best_score = 0.0, -1.0
    for angle in (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0):
        rot = small if angle == 0.0 else small.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        r_arr = np.clip((255.0 - np.asarray(rot, dtype=np.float32)) / 255.0, 0.0, 1.0)
        mask = _adaptive_ink_mask(r_arr)
        score = float(np.var(mask.sum(axis=1)))
        if angle == 0.0:
            score *= 1.02
        if score > best_score:
            best_score, best_angle = score, angle
    if abs(best_angle) < 1e-3:
        return gray
    return gray.rotate(best_angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)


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
            except (ValueError, OSError) as err:
                record_service_event("tulu-ocr", "base64_image_decode_fallback", "Input string not valid base64 image; trying file path", level="WARNING", exc=err)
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


def extract_tigalari_from_image(image_input: Union[str, bytes, Image.Image], min_similarity: float = 0.48) -> str:
    """
    Recognize rendered or printed Unicode 16.0 Tigalari glyphs from an image using
    illumination normalization, skew correction, projection segmentation, and cosine template matching.
    """
    bank = _get_tigalari_template_bank()
    if not bank:
        return ""

    templates = list(bank.items())
    tmpl_chars = [c for c, _ in templates]
    tmpl_matrix = np.stack([v for _, v in templates], axis=0)  # (N, 784)

    gray = _deskew_grayscale_image(preprocess_document_image(load_image(image_input)))
    arr = np.clip((255.0 - np.asarray(gray, dtype=np.float32)) / 255.0, 0.0, 1.0)
    mask = _adaptive_ink_mask(arr)

    # Segment horizontal lines
    row_ink = mask.sum(axis=1)
    min_row_ink = max(3, int(arr.shape[1] * 0.005))
    line_ranges: List[Tuple[int, int]] = []
    in_line = False
    start_r = 0
    for r, cnt in enumerate(row_ink):
        if cnt >= min_row_ink and not in_line:
            in_line = True
            start_r = r
        elif cnt < min_row_ink and in_line:
            in_line = False
            if r - start_r >= 6:
                line_ranges.append((start_r, r))
    if in_line and len(row_ink) - start_r >= 6:
        line_ranges.append((start_r, len(row_ink)))

    output_lines: List[str] = []
    for r0, r1 in line_ranges:
        line_arr = arr[r0:r1, :]
        line_mask = mask[r0:r1, :]
        col_ink = line_mask.sum(axis=0)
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

            glyph_vec = _crop_and_normalize_glyph(np.where(line_mask[:, c0:c1], line_arr[:, c0:c1], 0.0))
            if glyph_vec is None:
                continue
            sims = tmpl_matrix @ glyph_vec
            best_idx = int(np.argmax(sims))
            if float(sims[best_idx]) >= min_similarity:
                line_chars.append(tmpl_chars[best_idx])
        if line_chars:
            output_lines.append("".join(line_chars).strip())

    return "\n".join(output_lines)


def extract_text_with_metadata(
    image_input: Union[str, bytes, Image.Image],
    lang: str = "kan+eng",
    preprocess: bool = True,
) -> Dict[str, Any]:
    """Extract text while tracking active OCR engine, capability_state, and warnings."""
    img = load_image(image_input)
    warnings: List[str] = []

    if lang.lower() in ("tigalari", "tcy_tglr", "tigalari+kan"):
        tig_text = extract_tigalari_from_image(img)
        if tig_text:
            return {
                "raw_text": tig_text,
                "ocr_engine": "tigalari_ttf_template",
                "capability_state": CAPABILITY_READY,
                "status_reason": "Extracted glyphs via bundled Mallige Tigalari TTF template matcher",
                "warnings": warnings,
            }
        warnings.append("Tigalari TTF matcher extracted no glyphs; falling back to Tesseract OCR")

    proc_img = preprocess_document_image(img) if preprocess else img

    if not _HAS_PYTESSERACT:
        msg = "pytesseract dependency is missing; cannot run Tesseract OCR"
        warnings.append(msg)
        record_service_event(
            "tulu-ocr",
            "ocr_dependency_missing",
            msg,
            level="ERROR",
            capability_state=CAPABILITY_DEPENDENCY_MISSING,
        )
        tig_fallback = extract_tigalari_from_image(img)
        if tig_fallback:
            fb_msg = f"{msg}; used Tigalari glyph fallback"
            warnings.append(fb_msg)
            record_service_event(
                "tulu-ocr",
                "ocr_fallback_used",
                fb_msg,
                level="WARNING",
                capability_state=CAPABILITY_OCR_FALLBACK_USED,
            )
            return {
                "raw_text": tig_fallback,
                "ocr_engine": "tigalari_ttf_template_fallback",
                "capability_state": CAPABILITY_OCR_FALLBACK_USED,
                "status_reason": fb_msg,
                "warnings": warnings,
            }
        return {
            "raw_text": "",
            "ocr_engine": "none",
            "capability_state": CAPABILITY_DEPENDENCY_MISSING,
            "status_reason": msg,
            "warnings": warnings,
        }

    target_lang = lang if lang != "tigalari" else "kan+eng"
    primary_err: Optional[Exception] = None
    try:
        text = pytesseract.image_to_string(proc_img, lang=target_lang).strip()
        if text:
            state = CAPABILITY_OCR_FALLBACK_USED if warnings else CAPABILITY_READY
            return {
                "raw_text": text,
                "ocr_engine": f"tesseract:{target_lang}",
                "capability_state": state,
                "status_reason": warnings[0] if warnings else f"Extracted text via Tesseract ({target_lang})",
                "warnings": warnings,
            }
    except Exception as err:
        primary_err = err
        msg = f"Primary Tesseract OCR ({target_lang}) failed: {err}"
        warnings.append(msg)
        record_service_event(
            "tulu-ocr",
            "tesseract_primary_failed",
            msg,
            level="WARNING",
            capability_state=CAPABILITY_OCR_FALLBACK_USED,
            exc=err,
        )

    # Fallback 1: English Tesseract if requested lang/kan traineddata failed
    if target_lang != "eng":
        try:
            text = pytesseract.image_to_string(proc_img, lang="eng").strip()
            if text:
                fb_msg = f"Fell back to Tesseract lang='eng' after '{target_lang}' yielded no text"
                warnings.append(fb_msg)
                record_service_event(
                    "tulu-ocr",
                    "ocr_fallback_used",
                    fb_msg,
                    level="WARNING",
                    capability_state=CAPABILITY_OCR_FALLBACK_USED,
                )
                return {
                    "raw_text": text,
                    "ocr_engine": "tesseract:eng_fallback",
                    "capability_state": CAPABILITY_OCR_FALLBACK_USED,
                    "status_reason": fb_msg,
                    "warnings": warnings,
                }
        except Exception as eng_err:
            err_msg = f"Fallback Tesseract OCR (eng) failed: {eng_err}"
            warnings.append(err_msg)
            is_missing_bin = "tesseract" in str(eng_err).lower() and "not installed" in str(eng_err).lower()
            primary_err = eng_err
            record_service_event(
                "tulu-ocr",
                "tesseract_fallback_failed",
                err_msg,
                level="ERROR",
                capability_state=CAPABILITY_DEPENDENCY_MISSING if is_missing_bin else CAPABILITY_ERROR,
                exc=eng_err,
            )

    # Fallback 2: Tigalari TTF template matcher
    tig_fallback = extract_tigalari_from_image(img)
    if tig_fallback:
        fb_msg = "Tesseract unavailable/empty; extracted glyphs via Tigalari TTF template fallback"
        warnings.append(fb_msg)
        record_service_event(
            "tulu-ocr",
            "ocr_fallback_used",
            fb_msg,
            level="WARNING",
            capability_state=CAPABILITY_OCR_FALLBACK_USED,
        )
        return {
            "raw_text": tig_fallback,
            "ocr_engine": "tigalari_ttf_template_fallback",
            "capability_state": CAPABILITY_OCR_FALLBACK_USED,
            "status_reason": fb_msg,
            "warnings": warnings,
        }

    if primary_err is not None:
        err_text = str(primary_err).lower()
        is_missing = ("tesseract" in err_text and ("not installed" in err_text or "path" in err_text)) or isinstance(
            primary_err, FileNotFoundError
        )
        final_state = CAPABILITY_DEPENDENCY_MISSING if is_missing else CAPABILITY_ERROR
        return {
            "raw_text": "",
            "ocr_engine": "none",
            "capability_state": final_state,
            "status_reason": "; ".join(warnings) or str(primary_err),
            "warnings": warnings,
        }

    return {
        "raw_text": "",
        "ocr_engine": f"tesseract:{target_lang}",
        "capability_state": CAPABILITY_READY,
        "status_reason": "No text detected in image",
        "warnings": warnings,
    }


def extract_text_from_image(
    image_input: Union[str, bytes, Image.Image],
    lang: str = "kan+eng",
    preprocess: bool = True
) -> str:
    """Extract raw text via Tigalari glyph OCR (when lang='tigalari') or Tesseract OCR (`kan+eng`)."""
    return extract_text_with_metadata(image_input, lang=lang, preprocess=preprocess)["raw_text"]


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

    ocr_meta = extract_text_with_metadata(img, lang=lang, preprocess=True)
    raw_text = ocr_meta["raw_text"]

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
        "ocr_engine": ocr_meta["ocr_engine"],
        "capability_state": ocr_meta["capability_state"],
        "ocr_status_reason": ocr_meta["status_reason"],
        "warnings": ocr_meta["warnings"],
        "transliterations": {
            "tigalari": tigalari_full,
            "latin": latin_full,
        },
        "entities": entities,
        "translations": translated_lines,
        "line_count": len(lines),
    }
