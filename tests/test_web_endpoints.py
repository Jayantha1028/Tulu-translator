"""End-to-end HTTP tests for the Web Studio REST endpoints exposed in cli.py."""

import json
import socketserver
import threading
import unittest
import urllib.request

from kannada_tigalari_converter.cli import create_web_handler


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

        stroke_res = self._post("/api/recognize/strokes", {
            "strokes": [[{"x": 0.0, "y": 10.0}, {"x": 100.0, "y": 10.0}]]
        })
        self.assertTrue(stroke_res["success"])
        self.assertEqual(stroke_res["symbol"], "LINE")

        tts_res = self._post("/api/tts/synthesize", {"text": "ಸೊಲ್ಮೆಲು"})
        self.assertTrue(tts_res["success"])
        self.assertTrue(tts_res["audio_base64"])


if __name__ == "__main__":
    unittest.main()
