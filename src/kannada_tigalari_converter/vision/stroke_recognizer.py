"""
kannada_tigalari_converter.vision.stroke_recognizer
===================================================
Normalized multi-stroke geometric & point-cloud handwriting recognizer for the
interactive Magic Slate supporting Tigalari/Kannada vowels, consonants, digits, and shapes.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from ..core.paths import DATASETS_DIR

DEFAULT_EXTERNAL_TEMPLATES_PATH = os.path.join(
    DATASETS_DIR, "subsets", "regression", "external_stroke_templates.json"
)


class StrokePoint:
    def __init__(self, x: float, y: float):
        self.x = float(x)
        self.y = float(y)


# Prototype signatures: (normalized_aspect, stroke_count, closure_ratio, h_crossings, v_crossings, quadrants)
# Quadrants measure start->end tendencies and center curvature so shapes & Indic glyphs separate cleanly.
class CharacterStrokeRecognizer:
    """Classifies touch/pointer coordinate strokes into shapes, numerals, Latin, and Kannada/Tigalari glyphs."""

    CHAR_CATALOG: Dict[str, Dict[str, Any]] = {
        "STAR": {"label": "Star", "emoji": "⭐", "category": "shape"},
        "SUN": {"label": "Sun / Circle", "emoji": "☀️", "category": "shape"},
        "LINE": {"label": "Line", "emoji": "➖", "category": "shape"},
        "0": {"label": "Digit Zero (೦)", "emoji": "೦", "category": "number", "tigalari": "\U000113F0"},
        "1": {"label": "Number One (೧)", "emoji": "1️⃣", "category": "number", "tigalari": "\U000113F1"},
        "A": {"label": "Letter A", "emoji": "🅰️", "category": "latin"},
        "C": {"label": "Letter C", "emoji": "🅲", "category": "latin"},
        "L": {"label": "Letter L", "emoji": "🇱", "category": "latin"},
        "ಅ": {"label": "Kannada / Tulu Vowel 'A' (ಅ)", "emoji": "ಅ", "category": "indic", "tigalari": "\U00011380"},
        "ಆ": {"label": "Kannada / Tulu Vowel 'AA' (ಆ)", "emoji": "ಆ", "category": "indic", "tigalari": "\U00011381"},
        "ಇ": {"label": "Kannada / Tulu Vowel 'I' (ಇ)", "emoji": "ಇ", "category": "indic", "tigalari": "\U00011382"},
        "ಉ": {"label": "Kannada / Tulu Vowel 'U' (ಉ)", "emoji": "ಉ", "category": "indic", "tigalari": "\U00011384"},
        "ಎ": {"label": "Kannada / Tulu Vowel 'E' (ಎ)", "emoji": "ಎ", "category": "indic", "tigalari": "\U0001138A"},
        "ಕ": {"label": "Kannada / Tulu Consonant 'Ka' (ಕ)", "emoji": "ಕ", "category": "indic", "tigalari": "\U00011392"},
        "ಗ": {"label": "Kannada / Tulu Consonant 'Ga' (ಗ)", "emoji": "ಗ", "category": "indic", "tigalari": "\U00011394"},
        "ಚ": {"label": "Kannada / Tulu Consonant 'Cha' (ಚ)", "emoji": "ಚ", "category": "indic", "tigalari": "\U00011397"},
        "ಜ": {"label": "Kannada / Tulu Consonant 'Ja' (ಜ)", "emoji": "ಜ", "category": "indic", "tigalari": "\U00011399"},
        "ತ": {"label": "Kannada / Tulu Consonant 'Ta' (ತ)", "emoji": "ತ", "category": "indic", "tigalari": "\U000113A1"},
        "ದ": {"label": "Kannada / Tulu Consonant 'Da' (ದ)", "emoji": "ದ", "category": "indic", "tigalari": "\U000113A3"},
        "ನ": {"label": "Kannada / Tulu Consonant 'Na' (ನ)", "emoji": "ನ", "category": "indic", "tigalari": "\U000113A5"},
        "ಪ": {"label": "Kannada / Tulu Consonant 'Pa' (ಪ)", "emoji": "ಪ", "category": "indic", "tigalari": "\U000113A6"},
        "ಬ": {"label": "Kannada / Tulu Consonant 'Ba' (ಬ)", "emoji": "ಬ", "category": "indic", "tigalari": "\U000113A8"},
        "ಮ": {"label": "Kannada / Tulu Consonant 'Ma' (ಮ)", "emoji": "ಮ", "category": "indic", "tigalari": "\U000113AA"},
        "ಯ": {"label": "Kannada / Tulu Consonant 'Ya' (ಯ)", "emoji": "ಯ", "category": "indic", "tigalari": "\U000113AB"},
        "ರ": {"label": "Kannada / Tulu Consonant 'Ra' (ರ)", "emoji": "ರ", "category": "indic", "tigalari": "\U000113AC"},
        "ಲ": {"label": "Kannada / Tulu Consonant 'La' (ಲ)", "emoji": "ಲ", "category": "indic", "tigalari": "\U000113AD"},
        "ವ": {"label": "Kannada / Tulu Consonant 'Va' (ವ)", "emoji": "ವ", "category": "indic", "tigalari": "\U000113AE"},
        "ಸ": {"label": "Kannada / Tulu Consonant 'Sa' (ಸ)", "emoji": "ಸ", "category": "indic", "tigalari": "\U000113B1"},
        "ಹ": {"label": "Kannada / Tulu Consonant 'Ha' (ಹ)", "emoji": "ಹ", "category": "indic", "tigalari": "\U000113B2"},
        "ಳ": {"label": "Kannada / Tulu Consonant 'La_retro' (ಳ)", "emoji": "ಳ", "category": "indic", "tigalari": "\U000113B3"},
    }

    # Feature prototypes: (stroke_count_target, aspect, closure, path_to_diag, dx_signed, dy_signed)
    _PROTOTYPES: Dict[str, Tuple[float, float, float, float, float, float]] = {
        "ರ":   (1.0, 1.00, 0.15, 3.1, 0.0,  0.0),
        "SUN": (1.0, 1.35, 0.20, 3.0, 0.1,  0.0),
        "0":   (1.0, 0.72, 0.12, 2.8, 0.0,  0.0),
        "C":   (1.0, 0.85, 0.65, 2.1, 0.1,  0.8),
        "L":   (1.0, 0.85, 0.90, 1.5, 0.8,  0.8),
        "ಗ":   (1.0, 0.95, 0.80, 2.0, 0.7,  0.0),
        "ಲ":   (1.0, 1.15, 0.55, 2.9, 0.6, -0.3),
        "ಉ":   (1.0, 1.20, 0.60, 2.6, 0.8,  0.1),
        "ಅ":   (2.0, 1.00, 0.45, 3.0, 0.2,  0.0),
        "ಆ":   (2.0, 1.35, 0.45, 3.3, 0.4,  0.0),
        "ಇ":   (2.0, 0.95, 0.50, 2.8, 0.3,  0.3),
        "ಎ":   (2.0, 0.90, 0.55, 2.5, 0.1, -0.4),
        "ಚ":   (2.0, 1.05, 0.40, 2.7, 0.4, -0.2),
        "ಜ":   (2.0, 1.15, 0.55, 3.0, 0.5,  0.1),
        "ತ":   (2.0, 1.00, 0.35, 3.2, 0.0,  0.5),
        "ದ":   (2.0, 1.00, 0.60, 2.6, 0.5,  0.4),
        "ನ":   (2.0, 1.05, 0.65, 2.4, 0.6, -0.3),
        "ಪ":   (2.0, 1.10, 0.70, 2.5, 0.5, -0.6),
        "ಬ":   (2.0, 1.10, 0.35, 3.1, 0.3, -0.2),
        "ವ":   (2.0, 1.05, 0.40, 2.8, 0.2, -0.5),
        "ಕ":   (3.0, 0.78, 0.55, 3.0, 0.2,  0.2),
        "ಮ":   (3.0, 1.10, 0.50, 3.2, 0.4, -0.4),
        "ಯ":   (3.0, 1.25, 0.60, 3.4, 0.6, -0.3),
        "ಸ":   (3.0, 1.20, 0.55, 3.1, 0.5,  0.2),
        "ಹ":   (3.0, 1.15, 0.45, 3.3, 0.5,  0.3),
        "ಳ":   (3.0, 1.30, 0.50, 3.5, 0.7,  0.0),
        "A":   (3.0, 1.10, 0.75, 2.4, 0.5,  0.1),
    }

    def __init__(self, templates_path: Optional[str] = None) -> None:
        self._custom_templates: Dict[str, List[List[List[Tuple[float, float]]]]] = {}
        if templates_path:
            self.load_external_templates(templates_path)

    @staticmethod
    def _resample_stroke(stroke: List[Dict[str, float]], n_pts: int = 16) -> List[Tuple[float, float]]:
        pts = [(float(p["x"]), float(p["y"])) for p in stroke]
        if len(pts) <= 1:
            return pts * n_pts if pts else []
        dists = [0.0]
        for i in range(1, len(pts)):
            dists.append(dists[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
        total = dists[-1]
        if total < 1e-6:
            return [pts[0]] * n_pts
        step = total / max(1, n_pts - 1)
        out = [pts[0]]
        idx = 1
        for k in range(1, n_pts - 1):
            target_d = k * step
            while idx < len(dists) - 1 and dists[idx] < target_d:
                idx += 1
            d0, d1 = dists[idx - 1], dists[idx]
            ratio = (target_d - d0) / max(1e-6, d1 - d0)
            x = pts[idx - 1][0] + ratio * (pts[idx][0] - pts[idx - 1][0])
            y = pts[idx - 1][1] + ratio * (pts[idx][1] - pts[idx - 1][1])
            out.append((x, y))
        out.append(pts[-1])
        return out

    @staticmethod
    def _normalize_strokes(strokes: List[List[Dict[str, float]]]) -> Tuple[List[List[Tuple[float, float]]], float, float]:
        all_pts = [p for s in strokes for p in s]
        min_x = min(p["x"] for p in all_pts)
        max_x = max(p["x"] for p in all_pts)
        min_y = min(p["y"] for p in all_pts)
        max_y = max(p["y"] for p in all_pts)
        w = max(max_x - min_x, 1e-4)
        h = max(max_y - min_y, 1e-4)
        scale = max(w, h)
        normed = []
        for s in strokes:
            res = CharacterStrokeRecognizer._resample_stroke(s, 16)
            normed.append([((x - min_x) / scale, (y - min_y) / scale) for x, y in res])
        return normed, w, h

    def register_template(self, symbol: str, strokes: List[List[Dict[str, float]]]) -> None:
        """Register a custom handwritten stroke template for DTW matching."""
        if strokes and any(len(s) >= 2 for s in strokes):
            normed, _, _ = self._normalize_strokes(strokes)
            self._custom_templates.setdefault(symbol, []).append(normed)

    def register_external_templates(self, data: Dict[str, Any]) -> int:
        """Load external stroke templates from a parsed dict mapping or `{'templates': [...]}` schema."""
        count = 0
        if "templates" in data and isinstance(data["templates"], list):
            for entry in data["templates"]:
                sym = entry.get("symbol")
                strokes = entry.get("strokes")
                if sym and strokes:
                    self.register_template(sym, strokes)
                    count += 1
        else:
            for sym, samples in data.items():
                if not isinstance(samples, list):
                    continue
                # Accept either a single strokes list [[{x,y}, ...], ...] or list of exemplars
                if samples and isinstance(samples[0], list) and samples[0] and isinstance(samples[0][0], dict):
                    self.register_template(sym, samples)
                    count += 1
                else:
                    for strokes in samples:
                        if isinstance(strokes, list):
                            self.register_template(sym, strokes)
                            count += 1
        return count

    def load_external_templates(self, json_path: Optional[str] = None) -> int:
        """Load external stroke template exemplars from a JSON dataset file."""
        target = json_path or DEFAULT_EXTERNAL_TEMPLATES_PATH
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
        return self.register_external_templates(data)

    @staticmethod
    def _rotate_strokes_deg(strokes: List[List[Dict[str, float]]], angle_deg: float) -> List[List[Dict[str, float]]]:
        """Rotate raw stroke coordinates in-plane around their centroid."""
        if abs(angle_deg) < 1e-6:
            return strokes
        pts = [p for s in strokes for p in s]
        cx = sum(float(p["x"]) for p in pts) / len(pts)
        cy = sum(float(p["y"]) for p in pts) / len(pts)
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        out: List[List[Dict[str, float]]] = []
        for s in strokes:
            rot_s = []
            for p in s:
                dx = float(p["x"]) - cx
                dy = float(p["y"]) - cy
                rot_s.append({"x": cx + dx * cos_a - dy * sin_a, "y": cy + dx * sin_a + dy * cos_a})
            out.append(rot_s)
        return out

    @staticmethod
    def _straight_line_residual(stroke: List[Dict[str, float]]) -> Tuple[float, float, float]:
        """Return (end_to_end_length, max_perp_residual_ratio, abs_slope_or_inv) for straight-stroke checks."""
        x0, y0 = float(stroke[0]["x"]), float(stroke[0]["y"])
        x1, y1 = float(stroke[-1]["x"]), float(stroke[-1]["y"])
        dx, dy = x1 - x0, y1 - y0
        chord = math.hypot(dx, dy)
        if chord < 1e-6:
            return 0.0, 1.0, 1.0
        max_perp = 0.0
        for p in stroke:
            px, py = float(p["x"]), float(p["y"])
            perp = abs(dy * (px - x0) - dx * (py - y0)) / chord
            if perp > max_perp:
                max_perp = perp
        return chord, max_perp / chord, abs(dy) / max(abs(dx), 1e-6)

    @staticmethod
    def _stroke_sequence_distance(seq_a: List[Tuple[float, float]], seq_b: List[Tuple[float, float]]) -> float:
        n, m = len(seq_a), len(seq_b)
        dp = [[float("inf")] * (m + 1) for _ in range(n + 1)]
        dp[0][0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                d = math.hypot(seq_a[i - 1][0] - seq_b[j - 1][0], seq_a[i - 1][1] - seq_b[j - 1][1])
                dp[i][j] = d + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
        return dp[n][m] / max(1, n + m)

    def _extract_features(
        self, strokes: List[List[Dict[str, float]]], w: float, h: float
    ) -> Tuple[float, float, float, float, float, float]:
        aspect = w / max(h, 1e-4)
        diag = math.hypot(w, h)
        s0 = strokes[0]
        last_s = strokes[-1]
        dist_ends = math.hypot(last_s[-1]["x"] - s0[0]["x"], last_s[-1]["y"] - s0[0]["y"])
        closure = dist_ends / max(diag, 1e-4)

        path_len = 0.0
        for s in strokes:
            for i in range(1, len(s)):
                path_len += math.hypot(s[i]["x"] - s[i - 1]["x"], s[i]["y"] - s[i - 1]["y"])
        path_to_diag = path_len / max(diag, 1e-4)

        dx_signed = (last_s[-1]["x"] - s0[0]["x"]) / max(w, 1e-4)
        dy_signed = (last_s[-1]["y"] - s0[0]["y"]) / max(h, 1e-4)
        return (float(len(strokes)), aspect, closure, path_to_diag, dx_signed, dy_signed)

    def recognize(self, strokes: List[List[Dict[str, float]]]) -> Dict[str, Any]:
        """Recognize handwritten strokes and return top symbol + ranked candidates."""
        if not strokes:
            return {"matched": False, "symbol": None, "message": "No strokes provided"}

        all_points = [p for s in strokes for p in s]
        if len(all_points) < 2:
            return {"matched": False, "symbol": None, "message": "Too few points"}

        normed, w, h = self._normalize_strokes(strokes)
        feats = self._extract_features(strokes, w, h)
        stroke_count = len(strokes)
        aspect = feats[1]

        # Deterministic primitive line & vertical bar checks (resilient to noise & slant up to ~22 deg)
        if stroke_count == 1:
            chord, perp_ratio, slope = self._straight_line_residual(strokes[0])
            diag = math.hypot(w, h)
            is_straight = chord > 0.72 * max(diag, 1e-4) and perp_ratio <= 0.16
            if is_straight and slope <= 0.42:
                symbol = "LINE"
                candidates = [("LINE", 0.96), ("-", 0.72), ("1", 0.30)]
                return self._format_result(symbol, stroke_count, aspect, 0.96, candidates)
            if is_straight and slope >= 2.38:
                symbol = "1"
                candidates = [("1", 0.95), ("LINE", 0.45), ("ಇ", 0.30)]
                return self._format_result(symbol, stroke_count, aspect, 0.95, candidates)

        # Rank external / custom DTW templates across candidate slant angles (-20 to +20 deg)
        ranked: List[Tuple[str, float]] = []
        if self._custom_templates:
            rot_variants: List[Tuple[float, List[Tuple[float, float]]]] = []
            for deg in (0.0, -10.0, 10.0, -20.0, 20.0):
                r_strokes = self._rotate_strokes_deg(strokes, deg)
                r_normed, _, _ = self._normalize_strokes(r_strokes)
                rot_variants.append((abs(deg), [pt for s in r_normed for pt in s]))

            for sym, exemplars in self._custom_templates.items():
                best_conf = 0.0
                for tmpl_strokes in exemplars:
                    flat_tmpl = [pt for s in tmpl_strokes for pt in s]
                    stroke_pen = abs(len(tmpl_strokes) - stroke_count) * 0.25
                    best_dtw = float("inf")
                    for abs_deg, flat_in in rot_variants:
                        dtw_d = self._stroke_sequence_distance(flat_in, flat_tmpl) + (0.008 * abs_deg / 20.0)
                        if dtw_d < best_dtw:
                            best_dtw = dtw_d
                    conf = max(0.05, min(0.99, math.exp(-3.2 * (best_dtw + stroke_pen))))
                    if conf > best_conf:
                        best_conf = conf
                ranked.append((sym, best_conf))

        # Score against structural prototypes
        weights = (1.6, 1.0, 1.3, 0.45, 0.55, 0.55)
        for sym, proto in self._PROTOTYPES.items():
            dist_sq = sum(wt * ((f - p) ** 2) for wt, f, p in zip(weights, feats, proto))
            conf = max(0.05, min(0.96, math.exp(-0.55 * math.sqrt(dist_sq))))
            ranked.append((sym, conf))

        # Keep highest confidence per symbol
        best_by_sym: Dict[str, float] = {}
        for sym, conf in ranked:
            if conf > best_by_sym.get(sym, 0.0):
                best_by_sym[sym] = conf
        candidates = sorted(best_by_sym.items(), key=lambda kv: kv[1], reverse=True)
        symbol, top_conf = candidates[0]
        return self._format_result(symbol, stroke_count, aspect, top_conf, candidates[:4])

    def _format_result(
        self,
        symbol: str,
        stroke_count: int,
        aspect: float,
        confidence: float,
        candidates: List[Tuple[str, float]],
    ) -> Dict[str, Any]:
        info = self.CHAR_CATALOG.get(symbol, {"label": symbol, "emoji": "✨", "category": "unknown"})
        return {
            "matched": True,
            "symbol": symbol,
            "tigalari": info.get("tigalari", ""),
            "label": info.get("label", symbol),
            "emoji": info.get("emoji", "✨"),
            "category": info.get("category", "indic"),
            "stroke_count": stroke_count,
            "aspect_ratio": round(aspect, 2),
            "confidence": round(float(confidence), 3),
            "candidates": [
                {
                    "symbol": sym,
                    "tigalari": self.CHAR_CATALOG.get(sym, {}).get("tigalari", ""),
                    "label": self.CHAR_CATALOG.get(sym, {}).get("label", sym),
                    "confidence": round(float(score), 3),
                }
                for sym, score in candidates
            ],
        }
