"""End-to-end HTTP tests for the Web Studio REST endpoints exposed in cli.py."""

import base64
import io
import json
import socketserver
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from PIL import Image, ImageDraw

from kannada_tigalari_converter.cli import create_web_handler
from kannada_tigalari_converter.core.observability import GLOBAL_LOGGER


class _QuietThreadingServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


class TestWebEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base_handler = create_web_handler()

        class QuietHandler(base_handler):
            def log_message(self, format, *args):
                pass

        cls.server = _QuietThreadingServer(("127.0.0.1", 0), QuietHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_status(self, path: str):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_status(self, path: str, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_codec_encode_decode_and_stats(self):
        stats = self._get("/api/codec/stats?text=solmelu")
        self.assertTrue(stats["success"])
        self.assertEqual(stats["discrete_codes"], [84, 40, 78, 102, 74, 37, 78, 33])

        enc = self._post("/api/codec/encode", {"text": "ಸೊಲ್ಮೆಲು"})
        self.assertTrue(enc["success"])
        self.assertEqual(enc["discrete_codes"], [84, 40, 78, 102, 74, 37, 78, 33])

        dec = self._post("/api/codec/decode", {"data": "84 40 78 102 74 37 78 33", "target": "tigalari"})
        self.assertTrue(dec["success"])
        self.assertEqual(dec["decoded"], "𑎱𑏆𑎭𑏐𑎪𑏁𑎭𑎻")
        self.assertEqual(dec["kannada"], "ಸೊಲ್ಮೆಲು")

    def test_strokes_tts_and_health(self):
        health = self._get("/api/health")
        self.assertEqual(health["status"], "healthy")
        self.assertIn("capabilities_status", health)

        stroke_res = self._post("/api/recognize/strokes", {
            "strokes": [[{"x": 0.0, "y": 10.0}, {"x": 100.0, "y": 10.0}]]
        })
        self.assertTrue(stroke_res["success"])
        self.assertEqual(stroke_res["symbol"], "LINE")

        tts_res = self._post("/api/tts/synthesize", {"text": "ಸೊಲ್ಮೆಲು"})
        self.assertTrue(tts_res["success"])
        self.assertIn("capability_state", tts_res)
        self.assertTrue(tts_res["audio_base64"])

    def test_asr_endpoint_returns_503_when_model_unavailable(self):
        import wave
        from kannada_tigalari_converter.asr.tulu_asr_engine import TuluSpeechRecognizer

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 3200)
        wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        def _broken_init(self_rec):
            self_rec.model = None
            self_rec.processor = None
            self_rec.phonetic_engine = None
            self_rec.capability_state = "model_unavailable"
            self_rec.status_reason = "Simulated Whisper load failure"

        with patch.object(TuluSpeechRecognizer, "_init_engine", _broken_init):
            broken_base = create_web_handler()

            class BrokenQuietHandler(broken_base):
                def log_message(self, format, *args):
                    pass

            srv = _QuietThreadingServer(("127.0.0.1", 0), BrokenQuietHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/asr/transcribe?backend=whisper",
                    data=json.dumps({"audio_base64": wav_b64}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                code = ctx.exception.code
                payload = json.loads(ctx.exception.read().decode("utf-8"))
                self.assertEqual(code, 503)
                self.assertFalse(payload["success"])
                self.assertEqual(payload["capability_state"], "model_unavailable")
                self.assertIn("error", payload)

                with self.assertRaises(urllib.error.HTTPError) as get_ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/asr/test-sample?backend=auto&word=solmelu", timeout=5)
                get_code = get_ctx.exception.code
                get_payload = json.loads(get_ctx.exception.read().decode("utf-8"))
                self.assertEqual(get_code, 503)
                self.assertFalse(get_payload["success"])
                self.assertEqual(get_payload["capability_state"], "model_unavailable")

                # Health endpoint on that same server must now reflect degraded runtime
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as hresp:
                    self.assertEqual(hresp.status, 200)
                    hdata = json.loads(hresp.read().decode("utf-8"))
                    self.assertEqual(hdata["status"], "degraded")
                    self.assertIn("asr_runtime_whisper", hdata["degraded_capabilities"])
            finally:
                srv.shutdown()
                srv.server_close()

        recent_asr = GLOBAL_LOGGER.tail(limit=10, service="tulu-asr")
        self.assertTrue(any(e["level"] == "ERROR" for e in recent_asr))

    def test_ocr_endpoint_reports_dependency_missing_and_fallback(self):
        from kannada_tigalari_converter.vision import tulu_ocr_service

        blank_img = Image.new("RGB", (180, 60), (255, 255, 255))
        buf = io.BytesIO()
        blank_img.save(buf, format="PNG")
        blank_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        with patch.object(tulu_ocr_service, "_HAS_PYTESSERACT", False):
            code, payload = self._post_status("/api/ocr/extract-and-translate", {"image": blank_b64, "lang": "kan+eng"})
            self.assertEqual(code, 503)
            self.assertFalse(payload["success"])
            self.assertEqual(payload["capability_state"], "dependency_missing")

        text_img = Image.new("RGB", (220, 60), (255, 255, 255))
        ImageDraw.Draw(text_img).text((12, 20), "hello tulu", fill=(0, 0, 0))
        tbuf = io.BytesIO()
        text_img.save(tbuf, format="PNG")
        text_b64 = base64.b64encode(tbuf.getvalue()).decode("ascii")

        calls = []
        def _fake_tess(img_arg, lang="kan+eng", **kwargs):
            calls.append(lang)
            if lang == "kan+eng":
                raise RuntimeError("Missing kan.traineddata")
            return "hello tulu"

        with patch.object(tulu_ocr_service.pytesseract, "image_to_string", side_effect=_fake_tess):
            code, payload = self._post_status("/api/ocr/extract-and-translate", {"image": text_b64, "lang": "kan+eng"})
            self.assertEqual(code, 200)
            self.assertTrue(payload["success"])
            self.assertEqual(payload["capability_state"], "ocr_fallback_used")
            self.assertEqual(payload["ocr_engine"], "tesseract:eng_fallback")
            self.assertTrue(len(payload["warnings"]) >= 1)

    def test_tts_invalid_and_unavailable_neural_translators_fail_loudly(self):
        from kannada_tigalari_converter.nlp.neural_translator import NeuralTuluTranslator
        from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import TuluNMTInference
        from kannada_tigalari_converter.nlp.kn_en_translator import KannadaEnglishTranslator

        tts_code, tts_payload = self._post_status("/api/tts/synthesize", {"text": "   "})
        self.assertEqual(tts_code, 400)
        self.assertFalse(tts_payload["success"])

        with patch.object(NeuralTuluTranslator, "check_slm_availability", return_value={"available": False, "target_installed": False}):
            with patch.object(TuluNMTInference, "is_available", return_value=False):
                nmt_code, nmt_payload = self._post_status(
                    "/api/translate/neural", {"text": "ಯಾನ್ ಇಲ್ಲಗ್ ಬರ್ಪೆ", "engine": "neural_slm"}
                )
                self.assertEqual(nmt_code, 503)
                self.assertFalse(nmt_payload["success"])
                self.assertEqual(nmt_payload["engine_used"], "hybrid_fallback")

        with patch.object(
            KannadaEnglishTranslator,
            "get_capability_status",
            return_value={"ready": False, "capability_state": "model_unavailable", "reason": "Missing checkpoint"},
        ):
            kn_code, kn_payload = self._post_status(
                "/api/translate/kn-en", {"text": "namaskaara", "neural_only": True}
            )
            self.assertEqual(kn_code, 503)
            self.assertFalse(kn_payload["success"])
            self.assertEqual(kn_payload["capability_state"], "model_unavailable")

    def test_health_endpoint_reports_degraded_and_unhealthy_states(self):
        import builtins
        import shutil
        import tempfile
        from kannada_tigalari_converter import cli as cli_mod

        with tempfile.TemporaryDirectory() as empty_models:
            with patch.object(cli_mod, "MODELS_DIR", empty_models):
                code, data = self._get_status("/api/health")
                self.assertEqual(code, 200)
                self.assertEqual(data["status"], "degraded")
                self.assertIn("phonetic_ctc_checkpoint", data["degraded_capabilities"])
                self.assertIn("tulu_nmt_checkpoint", data["degraded_capabilities"])

        # Unhealthy (HTTP 503) when ALL optional ML/OCR runtime capabilities are unavailable
        orig_import = builtins.__import__

        def _no_ml_import(name, *args, **kwargs):
            if name in ("torch", "transformers"):
                raise ImportError(f"Simulated missing {name}")
            return orig_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as empty_models:
            with patch.object(cli_mod, "MODELS_DIR", empty_models):
                with patch.object(shutil, "which", return_value=None):
                    with patch.object(builtins, "__import__", side_effect=_no_ml_import):
                        code, data = self._get_status("/api/health")
                        self.assertEqual(code, 503)
                        self.assertEqual(data["status"], "unhealthy")
                        self.assertEqual(data["capabilities_status"]["pytorch"], "dependency_missing")
                        self.assertEqual(data["capabilities_status"]["tesseract_binary"], "dependency_missing")


if __name__ == "__main__":
    unittest.main()
