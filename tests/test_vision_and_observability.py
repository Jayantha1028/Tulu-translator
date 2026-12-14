"""
Unit Tests for Vision OCR, Handwriting Stroke Recognizer,
Telemetry Observability, and TuluMorphAnalyzer wrapper.
"""

import unittest
from PIL import Image, ImageDraw

from kannada_tigalari_converter.core.observability import (
    StructuredLogger,
    TelemetryTracker,
)
from kannada_tigalari_converter.nlp.tulu_morphology import TuluMorphAnalyzer
from kannada_tigalari_converter.vision.tulu_ocr_service import (
    preprocess_document_image,
    extract_entities_from_text,
    ocr_and_translate_document,
)
from kannada_tigalari_converter.vision.stroke_recognizer import (
    CharacterStrokeRecognizer,
)


class TestObservability(unittest.TestCase):
    def test_structured_logger(self):
        logger = StructuredLogger(max_entries=5)
        for i in range(10):
            logger.log(
                service="test-service" if i % 2 == 0 else "other-service",
                level="INFO",
                event="test_event",
                message=f"Log message {i}",
                duration_ms=float(i * 10),
            )

        entries = logger.tail(limit=10)
        self.assertLessEqual(len(entries), 5)
        self.assertEqual(entries[-1]["message"], "Log message 9")

        filtered = logger.tail(limit=10, service="other-service")
        self.assertTrue(all(e["service"] == "other-service" for e in filtered))

    def test_telemetry_tracker(self):
        tracker = TelemetryTracker(window_seconds=60)
        summary_empty = tracker.summary()
        self.assertEqual(summary_empty["request_count"], 0)
        self.assertEqual(summary_empty["p95_latency_ms"], 0.0)

        # Record latencies: 10ms, 20ms, 30ms, 40ms, 100ms (500 error)
        tracker.record(10.0, status_code=200)
        tracker.record(20.0, status_code=200)
        tracker.record(30.0, status_code=200)
        tracker.record(40.0, status_code=200)
        tracker.record(100.0, status_code=500)

        summary = tracker.summary()
        self.assertEqual(summary["request_count"], 5)
        self.assertEqual(summary["error_rate_pct"], 20.0)
        self.assertGreater(summary["p95_latency_ms"], 0.0)
        self.assertEqual(summary["min_latency_ms"], 10.0)
        self.assertEqual(summary["max_latency_ms"], 100.0)

    def test_record_service_event_and_capability_states(self):
        from kannada_tigalari_converter.core.observability import (
            CAPABILITY_MODEL_UNAVAILABLE,
            GLOBAL_LOGGER,
            record_service_event,
        )
        from kannada_tigalari_converter.asr.tulu_phonetic_asr import TuluPhoneticASRInference
        from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import TuluNMTInference

        entry = record_service_event(
            "test-capability",
            "simulated_failure",
            "Model checkpoint missing",
            level="ERROR",
            capability_state=CAPABILITY_MODEL_UNAVAILABLE,
            exc=FileNotFoundError("missing.pt"),
        )
        self.assertEqual(entry["extra"]["capability_state"], CAPABILITY_MODEL_UNAVAILABLE)
        self.assertEqual(entry["extra"]["error_type"], "FileNotFoundError")

        phon = TuluPhoneticASRInference(model_path="/nonexistent/phonetic.pt", device="cpu")
        self.assertEqual(phon.capability_state, "model_unavailable")
        self.assertIsNone(phon.model)

        nmt = TuluNMTInference(model_path="/nonexistent/nmt.pt")
        nmt_cap = nmt.get_capability_status()
        self.assertFalse(nmt_cap["ready"])
        self.assertEqual(nmt_cap["capability_state"], "model_unavailable")
        self.assertTrue(any(e["event"] == "model_unavailable" for e in GLOBAL_LOGGER.tail(limit=10, service="tulu-nmt")))


class TestMorphologyAnalyzerWrapper(unittest.TestCase):
    def setUp(self):
        self.analyzer = TuluMorphAnalyzer()

    def test_lemmatize(self):
        lemma = self.analyzer.lemmatize("ಇಲ್ಲಗ್")
        self.assertEqual(lemma, "ಇಲ್ಲ")

    def test_predict_pos(self):
        pos = self.analyzer.predict_pos("ಇಲ್ಲ")
        self.assertEqual(pos, "noun")

    def test_parse_morphemes(self):
        parsed = self.analyzer.parse("ಇಲ್ಲಗ್")
        self.assertIsInstance(parsed, list)
        self.assertGreaterEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["surface"], "ಇಲ್ಲ")
        self.assertEqual(parsed[1]["tag"], "DAT")
        self.assertTrue("meaning" in parsed[1] or "gloss" in parsed[1])


class TestVisionOCRAndEntities(unittest.TestCase):
    def test_preprocess_document_image(self):
        img = Image.new("RGB", (100, 100), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), "ತುಳು", fill=(0, 0, 0))

        processed = preprocess_document_image(img)
        self.assertIsInstance(processed, Image.Image)
        self.assertEqual(processed.size, (100, 100))

    def test_extract_entities_from_text(self):
        sample_text = (
            "In Kudla (ಕುಡ್ಲ) near ಕದ್ರಿ temple, invoice #901 was issued on 2026-11-05 "
            "for ₹1,500 by support@tulutrust.org or call +91-98765-43210. "
            "Dated in Saka 1948."
        )
        entities = extract_entities_from_text(sample_text)
        self.assertIn("support@tulutrust.org", entities["emails"])
        self.assertIn("2026-11-05", entities["dates"])
        self.assertTrue(any("1,500" in a for a in entities["monetary_amounts"]))
        self.assertIn("ಕುಡ್ಲ", entities["tulu_cultural_entities"])
        self.assertIn("ಕದ್ರಿ", entities["tulu_cultural_entities"])
        self.assertTrue(len(entities["historical_eras"]) >= 1)

    def test_ocr_and_translate_document(self):
        # Create a test synthetic image with text
        img = Image.new("RGB", (200, 60), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((10, 20), "hello world", fill=(0, 0, 0))

        res = ocr_and_translate_document(img, lang="eng")
        self.assertIn("dimensions", res)
        self.assertIn("raw_text", res)
        self.assertIn("entities", res)
        self.assertIn("translations", res)

    def test_tigalari_ttf_glyph_ocr(self):
        import os
        from PIL import ImageFont
        from kannada_tigalari_converter.vision.tulu_ocr_service import extract_tigalari_from_image

        font_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "src", "web", "fonts", "Mallige_Unicode_v2.ttf",
        )
        if not os.path.isfile(font_path):
            self.skipTest("Mallige_Unicode_v2.ttf missing")
        font = ImageFont.truetype(font_path, 48)
        img = Image.new("L", (340, 100), 255)
        draw = ImageDraw.Draw(img)
        draw.text((24, 20), "\U00011380 \U00011392 \U000113B1", font=font, fill=0)
        recognized = extract_tigalari_from_image(img)
        self.assertIn("\U00011380", recognized)
        self.assertIn("\U00011392", recognized)
        self.assertIn("\U000113B1", recognized)

    @staticmethod
    def _cer(pred: str, ref: str) -> float:
        p = " ".join(pred.split())
        r = " ".join(ref.split())
        if not r:
            return 0.0
        dp = list(range(len(r) + 1))
        for i, c1 in enumerate(p, 1):
            new_dp = [i]
            for j, c2 in enumerate(r, 1):
                new_dp.append(min(new_dp[-1] + 1, dp[j] + 1, dp[j - 1] + (0 if c1 == c2 else 1)))
            dp = new_dp
        return dp[-1] / len(r)

    def test_real_raster_book_scan_ocr(self):
        """Evaluate OCR against genuine raster scan crops from Ullal Rani Abbakka PDF (not synthetic)."""
        import json
        import os
        import shutil
        from kannada_tigalari_converter.core.paths import DATASETS_DIR
        from kannada_tigalari_converter.vision.tulu_ocr_service import extract_text_from_image

        if shutil.which("tesseract") is None:
            self.skipTest("Tesseract binary unavailable")
        try:
            import pytesseract
            if "kan" not in pytesseract.get_languages(config=""):
                self.skipTest("Tesseract Kannada (kan) language data unavailable")
        except Exception as exc:
            self.skipTest(f"pytesseract unavailable: {exc}")

        repo_root = os.path.dirname(DATASETS_DIR)
        manifest_path = os.path.join(DATASETS_DIR, "subsets", "regression", "ocr_real_scans", "manifest.json")
        self.assertTrue(os.path.isfile(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        for sample in manifest["samples"]:
            img_path = os.path.join(repo_root, sample["image_path"])
            self.assertTrue(os.path.isfile(img_path))
            out = extract_text_from_image(img_path, lang=sample["lang"], preprocess=True)
            for kw in sample["expected_keywords"]:
                self.assertIn(kw, out, f"Missing expected real-scan token '{kw}' in {sample['id']}")
            if sample["id"] == "ullal_abbakka_p04_scan":
                cer = self._cer(out, sample["reference_text"])
                self.assertLessEqual(cer, 0.12, f"Paragraph real-scan CER too high: {cer:.4f}")

    def test_degraded_tigalari_ocr_blur_tilt_and_shadow(self):
        """Test Tigalari OCR under Gaussian blur, uneven shadow gradient + noise, and +/-4 deg tilt."""
        import os
        import numpy as np
        from PIL import ImageFilter, ImageFont
        from kannada_tigalari_converter.core.kannada_tigalari import kannada_to_tigalari
        from kannada_tigalari_converter.vision.tulu_ocr_service import extract_tigalari_from_image

        font_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "src", "web", "fonts", "Mallige_Unicode_v2.ttf",
        )
        if not os.path.isfile(font_path):
            self.skipTest("Mallige_Unicode_v2.ttf missing")

        ref_tig = kannada_to_tigalari("ತುಳು ಸೊಲ್ಮೆಲು")
        font = ImageFont.truetype(font_path, 48)
        clean_img = Image.new("RGB", (600, 140), (255, 255, 255))
        ImageDraw.Draw(clean_img).text((24, 36), ref_tig, font=font, fill=(10, 10, 10))

        arr = np.asarray(clean_img.convert("L"), dtype=np.float32)
        grad = np.linspace(0.55, 1.0, arr.shape[1])[None, :]
        rng = np.random.default_rng(42)
        shadow_noise = Image.fromarray(
            np.clip(arr * grad + rng.normal(0.0, 14.0, arr.shape), 0.0, 255.0).astype(np.uint8)
        )

        degraded_cases = [
            ("blur_r1", clean_img.filter(ImageFilter.GaussianBlur(radius=1.0)), 0.30),
            ("shadow_and_noise", shadow_noise, 0.30),
            ("tilt_plus_4deg", clean_img.rotate(4.0, expand=True, fillcolor=(255, 255, 255)), 0.50),
            ("tilt_minus_4deg", clean_img.rotate(-4.0, expand=True, fillcolor=(255, 255, 255)), 0.55),
        ]
        for label, deg_img, max_cer in degraded_cases:
            pred = extract_tigalari_from_image(deg_img)
            self.assertTrue(len(pred) >= 4, f"OCR collapsed on {label}: {pred!r}")
            cer = self._cer(pred, ref_tig)
            self.assertLessEqual(cer, max_cer, f"{label} CER {cer:.3f} exceeded {max_cer}: {pred!r}")


class TestStrokeRecognizer(unittest.TestCase):
    def setUp(self):
        self.recognizer = CharacterStrokeRecognizer()

    def test_recognize_empty(self):
        res = self.recognizer.recognize([])
        self.assertFalse(res["matched"])

    def test_recognize_horizontal_line(self):
        # Straight horizontal stroke
        line_stroke = [[{"x": float(x), "y": 10.0} for x in range(0, 100, 5)]]
        res = self.recognizer.recognize(line_stroke)
        self.assertTrue(res["matched"])
        self.assertEqual(res["symbol"], "LINE")

    def test_recognize_vertical_stroke(self):
        # Straight vertical stroke (aspect < 0.4)
        vert_stroke = [[{"x": 10.0, "y": float(y)} for y in range(0, 100, 5)]]
        res = self.recognizer.recognize(vert_stroke)
        self.assertTrue(res["matched"])
        self.assertEqual(res["symbol"], "1")
        self.assertIn("candidates", res)
        self.assertGreaterEqual(len(res["candidates"]), 1)

    def test_dtw_custom_template_registration(self):
        zig = [
            [{"x": 0.0, "y": 0.0}, {"x": 50.0, "y": 50.0}, {"x": 10.0, "y": 100.0}],
            [{"x": 55.0, "y": 0.0}, {"x": 55.0, "y": 100.0}],
        ]
        self.recognizer.register_template("ಆ", zig)
        res = self.recognizer.recognize(zig)
        self.assertTrue(res["matched"])
        self.assertEqual(res["symbol"], "ಆ")
        self.assertEqual(res["tigalari"], "\U00011381")

    def test_load_external_stroke_templates(self):
        """Load non-test-authored external stroke templates JSON and recognize each glyph."""
        import json
        from kannada_tigalari_converter.vision.stroke_recognizer import DEFAULT_EXTERNAL_TEMPLATES_PATH

        rec = CharacterStrokeRecognizer()
        loaded = rec.load_external_templates(DEFAULT_EXTERNAL_TEMPLATES_PATH)
        self.assertGreaterEqual(loaded, 10)
        with open(DEFAULT_EXTERNAL_TEMPLATES_PATH, "r", encoding="utf-8") as f:
            ext = json.load(f)
        for entry in ext["templates"]:
            res = rec.recognize(entry["strokes"])
            self.assertTrue(res["matched"])
            self.assertEqual(res["symbol"], entry["symbol"])

    def test_stroke_recognizer_adverse_angles_and_noise(self):
        """Test external templates and primitives under +/-18 deg rotation, Gaussian noise, shear, and point dropout."""
        import json
        import math
        import random
        from kannada_tigalari_converter.vision.stroke_recognizer import DEFAULT_EXTERNAL_TEMPLATES_PATH

        rec = CharacterStrokeRecognizer(templates_path=DEFAULT_EXTERNAL_TEMPLATES_PATH)
        with open(DEFAULT_EXTERNAL_TEMPLATES_PATH, "r", encoding="utf-8") as f:
            ext = json.load(f)

        rng = random.Random(42)

        def perturb(strokes, angle_deg=0.0, jitter=0.0, shear=0.0, drop_mid=False):
            pts = [p for s in strokes for p in s]
            cx = sum(p["x"] for p in pts) / len(pts)
            cy = sum(p["y"] for p in pts) / len(pts)
            rad = math.radians(angle_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            out = []
            for s in strokes:
                ns = []
                for idx, p in enumerate(s):
                    if drop_mid and 0 < idx < len(s) - 1 and idx % 2 == 1 and len(s) > 3:
                        continue
                    dx = p["x"] - cx
                    dy = p["y"] - cy
                    dx_s = dx + shear * dy
                    ns.append({
                        "x": cx + dx_s * ca - dy * sa + rng.gauss(0.0, jitter),
                        "y": cy + dx_s * sa + dy * ca + rng.gauss(0.0, jitter),
                    })
                out.append(ns)
            return out

        for angle, jitter, shear, drop_mid, min_acc in [
            (-18.0, 2.2, 0.0, False, 0.90),
            (18.0, 1.5, 0.0, False, 0.90),
            (12.0, 2.0, 0.18, True, 0.80),
        ]:
            hits = 0
            for entry in ext["templates"]:
                res = rec.recognize(
                    perturb(entry["strokes"], angle_deg=angle, jitter=jitter, shear=shear, drop_mid=drop_mid)
                )
                if res["symbol"] == entry["symbol"]:
                    hits += 1
            acc = hits / len(ext["templates"])
            self.assertGreaterEqual(acc, min_acc, f"Adverse accuracy {acc:.2f} below {min_acc} for angle={angle}")

        line_tilt = perturb([[{"x": 10.0 + i * 8.0, "y": 50.0} for i in range(12)]], angle_deg=15.0, jitter=2.2)
        one_tilt = perturb([[{"x": 50.0, "y": 10.0 + i * 8.0} for i in range(12)]], angle_deg=-15.0, jitter=2.2)
        self.assertEqual(rec.recognize(line_tilt)["symbol"], "LINE")
        self.assertEqual(rec.recognize(one_tilt)["symbol"], "1")


if __name__ == "__main__":
    unittest.main()
