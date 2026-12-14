#!/usr/bin/env python3
"""
Command Line Interface for Tulu & Kannada Transliterator.
Supports English / Latin, Kannada, and Tulu-Tigalari (Unicode 16.0).

Usage Examples:
    python cli.py "solmelu"                     # Latin -> Tigalari (default)
    python cli.py "solmelu" --to kannada        # Latin -> Kannada
    python cli.py "ನಮಸ್ಕಾರ" --to tigalari        # Kannada -> Tigalari
    python cli.py "𑎥𑎪𑎱𑏐𑎒𑎸𑎬" --to kannada      # Tigalari -> Kannada
    python cli.py --interactive                 # Interactive REPL
    python cli.py --web                         # Launch Web Transliterator
"""

import sys
import os
import argparse
from typing import Optional

# Ensure import works whether executed directly (`python cli.py`) or as package module
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from kannada_tigalari_converter.core import (
    transliterate,
    detect_script,
    inspect_codepoints,
    DATASETS_DIR,
    SUBSETS_DIR,
    WEB_DIR,
    resolve_dataset_path,
)
from kannada_tigalari_converter.core.paths import MODELS_DIR


def run_interactive(from_script="auto", to_script="tigalari", debug=False):
    print("=" * 60)
    print("  Tulu-Tigalari Interactive Transliterator")
    print("  Scripts supported: Latin (English), Kannada, Tigalari")
    print("=" * 60)
    print(f"Current mode: From [{from_script.upper()}] -> To [{to_script.upper()}]")
    print("Commands:")
    print("  :mode <from> <to>  - Change mode (e.g. ':mode latin kannada')")
    print("  :debug             - Toggle code point breakdown")
    print("  :help              - Show help")
    print("  exit / quit        - Exit REPL\n")

    while True:
        try:
            line = input(f"{from_script} > ").strip()
            if not line:
                continue
            if line.lower() in ("exit", "quit"):
                break
            if line.startswith(":mode"):
                parts = line.split()
                if len(parts) >= 3:
                    from_script, to_script = parts[1].lower(), parts[2].lower()
                    print(f"Mode set to: {from_script.upper()} -> {to_script.upper()}\n")
                else:
                    print("Usage: :mode <latin|kannada|tigalari|auto> <latin|kannada|tigalari>\n")
                continue
            if line.startswith(":debug"):
                debug = not debug
                print(f"Debug code point inspection: {'ENABLED' if debug else 'DISABLED'}\n")
                continue
            if line.startswith(":help"):
                print("Commands: :mode <from> <to>, :debug, exit\n")
                continue

            detected = detect_script(line) if from_script == "auto" else from_script
            out = transliterate(line, from_script=detected, to_script=to_script)
            print(f"Output ({to_script}): {out}")
            if debug:
                cps = " ".join(f"{c}({cp})" for c, cp in inspect_codepoints(out))
                print(f"Codepoints   : {cps}")
            print()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break
        except Exception as e:
            print(f"Error: {e}\n")


def create_web_handler(web_dir: Optional[str] = None):
    """Build the HTTP handler class serving the Web Studio UI and REST APIs."""
    import http.server
    import json
    import time

    target_dir = web_dir or (WEB_DIR if os.path.isdir(WEB_DIR) else os.path.join(CURRENT_DIR, "web"))

    # Lazy-load recognizers keyed by backend ('whisper', 'phonetic', 'auto')
    _recognizers: dict = {}

    def get_recognizer(backend: str = "whisper"):
        key = backend if backend in ("whisper", "phonetic", "auto") else "whisper"
        if key not in _recognizers:
            from kannada_tigalari_converter.asr.tulu_asr_engine import TuluSpeechRecognizer
            _recognizers[key] = TuluSpeechRecognizer(asr_backend=key)
        return _recognizers[key]

    class TuluWebRequestHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=target_dir, **kwargs)

        def do_POST(self):
            import urllib.parse
            parsed_url = urllib.parse.urlparse(self.path)
            req_path = parsed_url.path
            query_params = urllib.parse.parse_qs(parsed_url.query)
            t0 = time.time()
            status_code = 200
            event_name = "api_request"

            if req_path == "/api/asr/transcribe":
                event_name = "asr_transcribe"
                log_state = "ready"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)

                    content_type = self.headers.get("Content-Type", "")
                    audio_bytes = None
                    backend = query_params.get("backend", [self.headers.get("X-ASR-Backend", "whisper")])[0]

                    if "application/json" in content_type:
                        import base64
                        payload = json.loads(body.decode("utf-8"))
                        b64_data = payload.get("audio_base64", "")
                        if "," in b64_data:
                            b64_data = b64_data.split(",")[1]
                        audio_bytes = base64.b64decode(b64_data)
                        backend = payload.get("backend", backend)
                    elif "multipart/form-data" in content_type:
                        # Simple boundary-based extractor
                        boundary = content_type.split("boundary=")[-1].strip().encode()
                        parts = body.split(b"--" + boundary)
                        for part in parts:
                            if b'filename="' in part or b'name="audio"' in part:
                                header_end = part.find(b"\r\n\r\n")
                                if header_end != -1:
                                    audio_bytes = part[header_end + 4:].rstrip(b"\r\n")
                                    break
                    else:
                        # Raw audio payload
                        audio_bytes = body

                    if not audio_bytes:
                        status_code = 400
                        log_state = "error"
                        self._send_json({"success": False, "capability_state": "error", "error": "No audio data received"}, status=status_code)
                        return

                    recognizer = get_recognizer(backend)
                    if not recognizer.is_ready():
                        status_code = 503
                        log_state = recognizer.capability_state
                        self._send_json({
                            "success": False,
                            "backend": backend,
                            "capability_state": recognizer.capability_state,
                            "status_reason": recognizer.status_reason,
                            "error": f"ASR model unavailable ({recognizer.capability_state}): {recognizer.status_reason}",
                        }, status=status_code)
                        return

                    res = recognizer.transcribe(audio_bytes)
                    if res.capability_state in ("error", "model_unavailable", "dependency_missing") and not res.kannada:
                        status_code = 503
                        log_state = res.capability_state
                        self._send_json({
                            "success": False,
                            "backend": backend,
                            "error": res.status_reason or "ASR inference failed",
                            **res.to_dict(),
                        }, status=status_code)
                        return

                    log_state = res.capability_state
                    self._send_json({
                        "success": True,
                        "backend": backend,
                        **res.to_dict()
                    })
                except Exception as e:
                    status_code = 500
                    log_state = "error"
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=status_code)
                finally:
                    dur_ms = (time.time() - t0) * 1000
                    from kannada_tigalari_converter.core.observability import GLOBAL_TELEMETRY, record_service_event
                    GLOBAL_TELEMETRY.record(dur_ms, status_code=status_code)
                    lvl = "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 or log_state != "ready" else "INFO")
                    record_service_event("tulu-asr", event_name, f"HTTP {status_code} ({log_state})", level=lvl, capability_state=log_state, duration_ms=dur_ms)
                return

            elif self.path == "/api/translate/sentence":
                event_name = "translate_sentence"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    text = payload.get("text", "")
                    src = payload.get("source_lang", None)

                    from kannada_tigalari_converter.nlp.sentence_translator import FullSentenceTranslator
                    res = FullSentenceTranslator.translate(text, source_lang=src)
                    self._send_json({
                        "success": True,
                        "capability_state": "ready",
                        **res.to_dict()
                    })
                except Exception as e:
                    status_code = 500
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=status_code)
                finally:
                    dur_ms = (time.time() - t0) * 1000
                    from kannada_tigalari_converter.core.observability import GLOBAL_TELEMETRY, record_service_event
                    GLOBAL_TELEMETRY.record(dur_ms, status_code=status_code)
                    lvl = "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 else "INFO")
                    record_service_event("tulu-nmt", event_name, f"HTTP {status_code}", level=lvl, duration_ms=dur_ms)
                return

            elif self.path == "/api/translate/tulu-kn":
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    text = payload.get("text", "")

                    from kannada_tigalari_converter.nlp.sentence_translator import FullSentenceTranslator
                    res = FullSentenceTranslator.translate_tulu_to_kannada(text)
                    self._send_json({
                        "success": True,
                        "capability_state": "ready",
                        **res.to_dict()
                    })
                except Exception as e:
                    from kannada_tigalari_converter.core.observability import record_service_event
                    record_service_event("tulu-nmt", "translate_tulu_kn_error", str(e), level="ERROR", capability_state="error", exc=e)
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=500)
                return

            elif self.path == "/api/translate/kn-en":
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    text = payload.get("text", "")
                    neural_only = bool(payload.get("neural_only", False))

                    from kannada_tigalari_converter.nlp.kn_en_translator import KannadaEnglishTranslator
                    trans = KannadaEnglishTranslator()
                    cap = trans.get_capability_status()
                    if neural_only and not cap["ready"]:
                        self._send_json({
                            "success": False,
                            "error": cap["reason"],
                            "capability_state": cap["capability_state"],
                        }, status=503)
                        return
                    out = trans.translate(text)
                    self._send_json({
                        "success": True,
                        "source_text": text,
                        "translated_text": out,
                        "capability_state": "ready" if cap["ready"] else "fallback_used",
                        "status_reason": cap["reason"],
                    })
                except Exception as e:
                    from kannada_tigalari_converter.core.observability import record_service_event
                    record_service_event("kn-en-nmt", "translate_kn_en_error", str(e), level="ERROR", capability_state="error", exc=e)
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=500)
                return

            elif self.path == "/api/ocr/extract-and-translate":
                event_name = "ocr_extract_and_translate"
                log_state = "ready"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    content_type = self.headers.get("Content-Type", "")

                    image_data = None
                    lang = "kan+eng"

                    if "application/json" in content_type:
                        import base64
                        payload = json.loads(body.decode("utf-8"))
                        image_data = payload.get("image", payload.get("image_base64", ""))
                        lang = payload.get("lang", "kan+eng")
                    elif "multipart/form-data" in content_type:
                        boundary = content_type.split("boundary=")[-1].strip().encode()
                        parts = body.split(b"--" + boundary)
                        for part in parts:
                            if b'filename="' in part or b'name="image"' in part or b'name="file"' in part:
                                header_end = part.find(b"\r\n\r\n")
                                if header_end != -1:
                                    image_data = part[header_end + 4:].rstrip(b"\r\n")
                                    break
                    else:
                        image_data = body

                    if not image_data:
                        status_code = 400
                        log_state = "error"
                        self._send_json({"success": False, "capability_state": "error", "error": "No image data received"}, status=status_code)
                        return

                    from kannada_tigalari_converter.vision.tulu_ocr_service import ocr_and_translate_document
                    result = ocr_and_translate_document(image_data, lang=lang)
                    log_state = result.get("capability_state", "ready")
                    if log_state in ("dependency_missing", "error") and not result.get("raw_text"):
                        status_code = 503
                        self._send_json({
                            "success": False,
                            "error": result.get("ocr_status_reason") or "OCR service unavailable",
                            **result,
                        }, status=status_code)
                        return
                    self._send_json({
                        "success": True,
                        **result
                    })
                except Exception as e:
                    status_code = 500
                    log_state = "error"
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=status_code)
                finally:
                    dur_ms = (time.time() - t0) * 1000
                    from kannada_tigalari_converter.core.observability import GLOBAL_TELEMETRY, record_service_event
                    GLOBAL_TELEMETRY.record(dur_ms, status_code=status_code)
                    lvl = "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 or log_state != "ready" else "INFO")
                    record_service_event("tulu-ocr", event_name, f"HTTP {status_code} ({log_state})", level=lvl, capability_state=log_state, duration_ms=dur_ms)
                return

            elif self.path in ("/recognize/strokes", "/api/recognize/strokes"):
                event_name = "stroke_recognition"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    strokes = payload.get("strokes", [])

                    from kannada_tigalari_converter.vision.stroke_recognizer import CharacterStrokeRecognizer
                    recognizer = CharacterStrokeRecognizer()
                    result = recognizer.recognize(strokes)
                    self._send_json({
                        "success": True,
                        **result
                    })
                except Exception as e:
                    status_code = 500
                    self._send_json({"success": False, "error": str(e)}, status=status_code)
                finally:
                    dur_ms = (time.time() - t0) * 1000
                    from kannada_tigalari_converter.core.observability import GLOBAL_TELEMETRY, record_service_event
                    GLOBAL_TELEMETRY.record(dur_ms, status_code=status_code)
                    lvl = "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 else "INFO")
                    record_service_event("tulu-strokes", event_name, f"HTTP {status_code}", level=lvl, duration_ms=dur_ms)
                return

            elif self.path == "/api/tts/synthesize":
                event_name = "tts_synthesize"
                log_state = "ready"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    text = payload.get("text", "")
                    script = payload.get("script", "auto")
                    speed = float(payload.get("speed_rate", 1.0))

                    from kannada_tigalari_converter.asr.tulu_tts_engine import TuluTTSEngine
                    result = TuluTTSEngine.synthesize_speech(text, script=script, speed_rate=speed)
                    log_state = result.get("capability_state", "ready")
                    if not result.get("success"):
                        status_code = 400 if "Empty text" in result.get("error", "") else 503
                        self._send_json(result, status=status_code)
                        return
                    self._send_json(result)
                except Exception as e:
                    status_code = 500
                    log_state = "error"
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=status_code)
                finally:
                    dur_ms = (time.time() - t0) * 1000
                    from kannada_tigalari_converter.core.observability import GLOBAL_TELEMETRY, record_service_event
                    GLOBAL_TELEMETRY.record(dur_ms, status_code=status_code)
                    lvl = "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 else "INFO")
                    record_service_event("tulu-tts", event_name, f"HTTP {status_code} ({log_state})", level=lvl, capability_state=log_state, duration_ms=dur_ms)
                return

            elif self.path == "/api/translate/neural":
                event_name = "translate_neural_slm"
                log_state = "ready"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    text = payload.get("text", "")
                    src = payload.get("source_lang", None)
                    engine = payload.get("engine", "hybrid")

                    from kannada_tigalari_converter.nlp.neural_translator import NeuralTuluTranslator
                    translator = NeuralTuluTranslator(preferred_engine=engine)
                    res = translator.translate(text, source_lang=src)
                    log_state = res.capability_state
                    if engine == "neural_slm" and res.engine_used == "hybrid_fallback":
                        status_code = 503
                        self._send_json({
                            "success": False,
                            "error": res.status_reason or "Neural translation model unavailable",
                            **res.to_dict(),
                        }, status=status_code)
                        return
                    self._send_json({
                        "success": True,
                        **res.to_dict()
                    })
                except Exception as e:
                    status_code = 500
                    log_state = "error"
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=status_code)
                finally:
                    dur_ms = (time.time() - t0) * 1000
                    from kannada_tigalari_converter.core.observability import GLOBAL_TELEMETRY, record_service_event
                    GLOBAL_TELEMETRY.record(dur_ms, status_code=status_code)
                    lvl = "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 or log_state != "ready" else "INFO")
                    record_service_event("tulu-slm", event_name, f"HTTP {status_code} ({log_state})", level=lvl, capability_state=log_state, duration_ms=dur_ms)
                return

            elif req_path == "/api/dataset/export-lora":
                event_name = "export_lora_dataset"
                try:
                    from kannada_tigalari_converter.nlp.neural_translator import NeuralTuluTranslator
                    out_path = os.path.join(SUBSETS_DIR, "tulu_lora_sft_dataset.jsonl")
                    count = NeuralTuluTranslator.export_lora_sft_dataset(out_path)
                    self._send_json({
                        "success": True,
                        "record_count": count,
                        "file_path": out_path,
                    })
                except Exception as e:
                    status_code = 500
                    self._send_json({"success": False, "error": str(e)}, status=status_code)
                return

            elif req_path == "/api/codec/encode":
                event_name = "codec_encode"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    text = payload.get("text", "")
                    from kannada_tigalari_converter.core.tulu_phonetic_codec import TuluPhoneticCodec
                    stats = TuluPhoneticCodec.inspect_memory_stats(text)
                    self._send_json({
                        "success": True,
                        **stats,
                        "discrete_codes": TuluPhoneticCodec.encode(text),
                        "discrete_hex": TuluPhoneticCodec.encode_to_hex(text),
                    })
                except Exception as e:
                    status_code = 500
                    self._send_json({"success": False, "error": str(e)}, status=status_code)
                return

            elif req_path == "/api/codec/decode":
                event_name = "codec_decode"
                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length)
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    raw = payload.get("codes", payload.get("data", ""))
                    target = payload.get("target", "tigalari")
                    from kannada_tigalari_converter.core.tulu_phonetic_codec import (
                        TuluPhoneticCodec,
                        decode_from_custom_code,
                    )
                    if isinstance(raw, list):
                        codes = [int(x) for x in raw]
                    else:
                        s = str(raw).strip()
                        tokens = s.replace(",", " ").split()
                        has_hex_letters = any(any(c in "abcdefABCDEF" for c in tok) for tok in tokens)
                        is_hex = bool(tokens) and (bool(payload.get("is_hex")) or has_hex_letters) and all(
                            all(c in "0123456789abcdefABCDEF" for c in tok) and len(tok) == 2 for tok in tokens
                        )
                        if s.startswith("[") and s.endswith("]"):
                            codes = [int(x) for x in json.loads(s)]
                        elif is_hex:
                            codes = list(bytes.fromhex("".join(tokens)))
                        else:
                            codes = [int(x) for x in tokens]
                    decoded = decode_from_custom_code(codes, target_format=target)
                    self._send_json({
                        "success": True,
                        "target": target,
                        "codes": codes,
                        "tigalari": TuluPhoneticCodec.decode(codes, "tigalari"),
                        "kannada": TuluPhoneticCodec.decode(codes, "kannada"),
                        "roman": TuluPhoneticCodec.decode(codes, "roman"),
                        "decoded": decoded,
                    })
                except Exception as e:
                    status_code = 400
                    self._send_json({"success": False, "error": str(e)}, status=status_code)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_GET(self):
            t0 = time.time()
            status_code = 200

            if self.path in ("/health", "/api/health"):
                from kannada_tigalari_converter.core.observability import GLOBAL_TELEMETRY
                import shutil
                try:
                    import torch as _torch_chk
                    has_torch = _torch_chk is not None
                except ImportError:
                    has_torch = False
                try:
                    import transformers as _tf_chk
                    has_transformers = _tf_chk is not None
                except ImportError:
                    has_transformers = False

                whisper_ok = os.path.isdir(os.path.join(MODELS_DIR, "tulu_whisper_lora")) and os.path.isfile(
                    os.path.join(MODELS_DIR, "tulu_whisper_lora", "adapter_config.json")
                )
                capabilities_status = {
                    "web_assets": "ready" if os.path.isdir(target_dir) else "error",
                    "pytorch": "ready" if has_torch else "dependency_missing",
                    "transformers": "ready" if has_transformers else "dependency_missing",
                    "tesseract_binary": "ready" if shutil.which("tesseract") else "dependency_missing",
                    "whisper_lora_adapter": "ready" if whisper_ok else "model_unavailable",
                    "phonetic_ctc_checkpoint": "ready" if os.path.isfile(os.path.join(MODELS_DIR, "tulu_phonetic_ctc", "tulu_phonetic_asr.pt")) else "model_unavailable",
                    "tulu_nmt_checkpoint": "ready" if os.path.isfile(os.path.join(MODELS_DIR, "tulu_nmt", "tulu_nmt.pt")) else "model_unavailable",
                    "kn_en_checkpoint": "ready" if os.path.isfile(os.path.join(MODELS_DIR, "kn_en_seq2seq", "kn_en_seq2seq.pt")) else "model_unavailable",
                }
                for rec_key, rec_obj in _recognizers.items():
                    capabilities_status[f"asr_runtime_{rec_key}"] = rec_obj.capability_state

                degraded_caps = [
                    k for k, v in capabilities_status.items()
                    if v != "ready"
                ]
                optional_ml_keys = (
                    "pytorch",
                    "transformers",
                    "tesseract_binary",
                    "whisper_lora_adapter",
                    "phonetic_ctc_checkpoint",
                    "tulu_nmt_checkpoint",
                    "kn_en_checkpoint",
                )
                ready_ml_count = sum(1 for k in optional_ml_keys if capabilities_status.get(k) == "ready")
                if capabilities_status["web_assets"] != "ready" or ready_ml_count == 0:
                    health_state = "unhealthy"
                    http_status = 503
                elif degraded_caps:
                    health_state = "degraded"
                    http_status = 200
                else:
                    health_state = "healthy"
                    http_status = 200

                self._send_json({
                    "status": health_state,
                    "service": "tulu-unified-suite",
                    "telemetry": GLOBAL_TELEMETRY.summary(),
                    "capabilities_status": capabilities_status,
                    "degraded_capabilities": degraded_caps,
                }, status=http_status)
                return

            if self.path in ("/info", "/api/info"):
                self._send_json({
                    "name": "Tulu-Tigalari Multi-Engine Platform",
                    "version": "1.0.0",
                    "unicode_standard": "Unicode 16.0 (U+11380 - U+113FF)",
                    "port": self.server.server_address[1],
                    "corpus": {
                        "validation_words": 1000,
                        "canonical_words": 250,
                        "master_corpus_present": os.path.exists(os.path.join(DATASETS_DIR, "tulu_master_consolidated_corpus.csv")),
                    },
                    "capabilities": [
                        "kannada_tigalari_transliteration",
                        "sentence_translation_sov_svo",
                        "agglutinative_morphology",
                        "speech_to_text_whisper",
                        "text_to_speech_synthesis",
                        "vision_ocr_document",
                        "magic_slate_stroke_recognition",
                        "neural_slm_qwen_lora",
                        "offline_pwa_serviceworker",
                        "svg_card_export"
                    ]
                })
                return

            if self.path in ("/metrics", "/api/metrics"):
                from kannada_tigalari_converter.core.observability import GLOBAL_LOGGER, GLOBAL_TELEMETRY
                self._send_json({
                    "telemetry": GLOBAL_TELEMETRY.summary(),
                    "recent_logs": GLOBAL_LOGGER.tail(25)
                })
                return
            if self.path.startswith("/api/tts/synthesize"):
                try:
                    import urllib.parse
                    parsed = urllib.parse.urlparse(self.path)
                    params = urllib.parse.parse_qs(parsed.query)
                    text = params.get("text", [""])[0]
                    script = params.get("script", ["auto"])[0]
                    speed = float(params.get("speed_rate", ["1.0"])[0])

                    from kannada_tigalari_converter.asr.tulu_tts_engine import TuluTTSEngine
                    result = TuluTTSEngine.synthesize_speech(text, script=script, speed_rate=speed)
                    if not result.get("success"):
                        st = 400 if "Empty text" in result.get("error", "") else 503
                        self._send_json(result, status=st)
                        return
                    self._send_json(result)
                except Exception as e:
                    from kannada_tigalari_converter.core.observability import record_service_event
                    record_service_event("tulu-tts", "tts_get_error", str(e), level="ERROR", capability_state="error", exc=e)
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=500)
                return

            if self.path == "/api/translate/neural/status":
                try:
                    from kannada_tigalari_converter.nlp.neural_translator import NeuralTuluTranslator
                    status = NeuralTuluTranslator().check_slm_availability()
                    self._send_json({"success": True, **status})
                except Exception as e:
                    from kannada_tigalari_converter.core.observability import record_service_event
                    record_service_event("tulu-slm", "slm_status_error", str(e), level="ERROR", capability_state="error", exc=e)
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=500)
                return

            if self.path.startswith("/api/translate/neural"):
                try:
                    import urllib.parse
                    parsed = urllib.parse.urlparse(self.path)
                    params = urllib.parse.parse_qs(parsed.query)
                    text = params.get("text", [""])[0]
                    src = params.get("source_lang", [None])[0]
                    engine = params.get("engine", ["hybrid"])[0]

                    from kannada_tigalari_converter.nlp.neural_translator import NeuralTuluTranslator
                    res = NeuralTuluTranslator(preferred_engine=engine).translate(text, source_lang=src)
                    if engine == "neural_slm" and res.engine_used == "hybrid_fallback":
                        self._send_json({
                            "success": False,
                            "error": res.status_reason or "Neural translation model unavailable",
                            **res.to_dict(),
                        }, status=503)
                        return
                    self._send_json({
                        "success": True,
                        **res.to_dict()
                    })
                except Exception as e:
                    from kannada_tigalari_converter.core.observability import record_service_event
                    record_service_event("tulu-slm", "neural_get_error", str(e), level="ERROR", capability_state="error", exc=e)
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=500)
                return

            if self.path == "/api/dataset/export-lora":
                try:
                    from kannada_tigalari_converter.nlp.neural_translator import NeuralTuluTranslator
                    out_path = os.path.join(SUBSETS_DIR, "tulu_lora_sft_dataset.jsonl")
                    count = NeuralTuluTranslator.export_lora_sft_dataset(out_path)
                    self._send_json({
                        "success": True,
                        "record_count": count,
                        "file_path": out_path,
                    })
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=500)
                return

            if self.path.startswith("/api/translate/sentence"):
                try:
                    import urllib.parse
                    parsed = urllib.parse.urlparse(self.path)
                    params = urllib.parse.parse_qs(parsed.query)
                    text = params.get("text", [""])[0]
                    src = params.get("source_lang", [None])[0]

                    from kannada_tigalari_converter.nlp.sentence_translator import FullSentenceTranslator
                    res = FullSentenceTranslator.translate(text, source_lang=src)
                    self._send_json({
                        "success": True,
                        **res.to_dict()
                    })
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=500)
                return

            if self.path.startswith("/api/asr/test-sample"):
                try:
                    import urllib.parse
                    parsed = urllib.parse.urlparse(self.path)
                    params = urllib.parse.parse_qs(parsed.query)
                    word = params.get("word", ["ನಮಸ್ಕಾರ"])[0]
                    backend = params.get("backend", ["whisper"])[0]

                    from kannada_tigalari_converter.asr.tulu_audio_pipeline import SyntheticTuluAudioGenerator
                    sample_path = "/tmp/tulu_web_sample.wav"
                    SyntheticTuluAudioGenerator.synthesize_to_wav(word, sample_path)

                    recognizer = get_recognizer(backend)
                    if not recognizer.is_ready():
                        self._send_json({
                            "success": False,
                            "backend": backend,
                            "sample_word": word,
                            "capability_state": recognizer.capability_state,
                            "status_reason": recognizer.status_reason,
                            "error": f"ASR model unavailable ({recognizer.capability_state}): {recognizer.status_reason}",
                        }, status=503)
                        return

                    res = recognizer.transcribe(sample_path)
                    self._send_json({
                        "success": True,
                        "backend": backend,
                        "sample_word": word,
                        **res.to_dict()
                    })
                except Exception as e:
                    from kannada_tigalari_converter.core.observability import record_service_event
                    record_service_event("tulu-asr", "asr_test_sample_error", str(e), level="ERROR", capability_state="error", exc=e)
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=500)
                return

            if self.path.startswith("/api/codec/stats"):
                try:
                    import urllib.parse
                    parsed = urllib.parse.urlparse(self.path)
                    params = urllib.parse.parse_qs(parsed.query)
                    text = params.get("text", [""])[0]
                    from kannada_tigalari_converter.core.tulu_phonetic_codec import TuluPhoneticCodec
                    stats = TuluPhoneticCodec.inspect_memory_stats(text)
                    self._send_json({
                        "success": True,
                        "discrete_codes": TuluPhoneticCodec.encode(text),
                        "discrete_hex": TuluPhoneticCodec.encode_to_hex(text),
                        **stats,
                    })
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=500)
                return

            if self.path.startswith("/api/translate/tulu-kn"):
                try:
                    import urllib.parse
                    parsed = urllib.parse.urlparse(self.path)
                    params = urllib.parse.parse_qs(parsed.query)
                    text = params.get("text", [""])[0]

                    from kannada_tigalari_converter.nlp.sentence_translator import FullSentenceTranslator
                    res = FullSentenceTranslator.translate_tulu_to_kannada(text)
                    self._send_json({
                        "success": True,
                        **res.to_dict()
                    })
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=500)
                return

            if self.path.startswith("/api/translate/kn-en"):
                try:
                    import urllib.parse
                    parsed = urllib.parse.urlparse(self.path)
                    params = urllib.parse.parse_qs(parsed.query)
                    text = params.get("text", [""])[0]
                    neural_only = params.get("neural_only", ["false"])[0].lower() in ("1", "true", "yes")

                    from kannada_tigalari_converter.nlp.kn_en_translator import KannadaEnglishTranslator
                    trans = KannadaEnglishTranslator()
                    cap = trans.get_capability_status()
                    if neural_only and not cap["ready"]:
                        self._send_json({
                            "success": False,
                            "error": cap["reason"],
                            "capability_state": cap["capability_state"],
                        }, status=503)
                        return
                    out = trans.translate(text)
                    self._send_json({
                        "success": True,
                        "source_text": text,
                        "translated_text": out,
                        "capability_state": "ready" if cap["ready"] else "fallback_used",
                        "status_reason": cap["reason"],
                    })
                except Exception as e:
                    from kannada_tigalari_converter.core.observability import record_service_event
                    record_service_event("kn-en-nmt", "kn_en_get_error", str(e), level="ERROR", capability_state="error", exc=e)
                    self._send_json({"success": False, "capability_state": "error", "error": str(e)}, status=500)
                return

            super().do_GET()

        def _send_json(self, data: dict, status: int = 200):
            response = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(response)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(response)

    return TuluWebRequestHandler


def launch_web(port=9000):
    """Launches the local web transliterator & ASR speech studio in browser."""
    import socket
    import socketserver
    import threading
    import webbrowser

    web_dir = WEB_DIR if os.path.isdir(WEB_DIR) else os.path.join(CURRENT_DIR, "web")
    if not os.path.isdir(web_dir):
        print(f"Error: Web directory not found at {web_dir}")
        return

    handler = create_web_handler(web_dir)

    # Find free port if requested port is taken
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        s.close()
    except OSError:
        port = port + 1

    class ThreadingServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = ThreadingServer(("127.0.0.1", port), handler)
    url = f"http://localhost:{port}/index.html"
    print(f"Serving Tulu Transliterator & Speech Studio at {url}")
    print("Press Ctrl+C to stop the web server.\n")

    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    webbrowser.open(url)

    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping web server.")
        httpd.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="Tulu-Tigalari & Kannada Transliteration CLI (Unicode 16.0 Standard)."
    )
    parser.add_argument("text", nargs="?", help="Text to transliterate")
    parser.add_argument(
        "-f", "--from", dest="from_script", default="auto",
        choices=["auto", "latin", "kannada", "tigalari", "custom_code"],
        help="Source script (default: auto detect)"
    )
    parser.add_argument(
        "-t", "--to", dest="to_script", default="tigalari",
        choices=["latin", "kannada", "tigalari", "tigalari_custom", "custom_code"],
        help="Target script (default: tigalari)"
    )
    parser.add_argument(
        "--script-mode", dest="script_mode", default="unicode",
        choices=["unicode", "custom"],
        help="Tigalari script standard: 'unicode' (main official Unicode 16.0 standard, default) or 'custom' (Custom PUA scripting)"
    )
    parser.add_argument(
        "-r", "--reverse", action="store_true",
        help="Reverse conversion shortcut (Tigalari -> Kannada, or Kannada -> Latin)"
    )
    parser.add_argument(
        "-d", "--debug", action="store_true",
        help="Display Unicode code points for each character"
    )
    parser.add_argument(
        "-i", "--interactive", action="store_true",
        help="Start interactive conversion prompt"
    )
    parser.add_argument(
        "-w", "--web", action="store_true",
        help="Launch the interactive Web Transliterator in your browser"
    )
    parser.add_argument(
        "-l", "--lookup", dest="lookup_word",
        help="Lookup native Tulu word meaning from English or Kannada"
    )
    parser.add_argument(
        "--historical", dest="historical_query", nargs="?", const="",
        help="Search 1886 Basel Mission historical Tulu dictionary (Rev. August Männer)"
    )
    parser.add_argument(
        "--historical-domain", dest="historical_domain", default=None,
        help="Filter historical dictionary by cultural/semantic domain"
    )
    parser.add_argument(
        "--historical-pos", dest="historical_pos", default=None,
        help="Filter historical dictionary by part of speech (noun, verb, adjective, adverb)"
    )
    parser.add_argument(
        "--list-aatana-books", dest="aatana_search", nargs="?", const="",
        help="List or search 210 digitized Tulu books from AATA Digital Library (aatana.org/book-library/)"
    )
    parser.add_argument(
        "--ocr-aatana-book", dest="ocr_book_id",
        help="Run Kannada OCR on an AATA book by ID or title (e.g. --ocr-aatana-book 1)"
    )
    parser.add_argument(
        "--ocr-pages", dest="ocr_pages", default="3,4",
        help="Comma-separated page numbers for OCR processing (default: 3,4)"
    )
    parser.add_argument(
        "--ocr-all-local", action="store_true",
        help="Run full-book Kannada digital/Tesseract OCR on every PDF in downloads/ and update CSVs"
    )
    parser.add_argument(
        "--train-kn-en", action="store_true",
        help="Train the offline Attention Seq2Seq KN-EN translator on parallel corpus"
    )
    parser.add_argument(
        "--train-nmt", action="store_true",
        help="Train the offline Attention Seq2Seq Tulu <-> English NMT model"
    )
    parser.add_argument(
        "--nmt-benchmark", action="store_true",
        help="Display Tulu-NMT FLORES-200 parallel benchmark and evaluation metrics"
    )
    parser.add_argument(
        "--validate-models", action="store_true",
        help="Run held-out ASR/NMT empirical validation with WER/CER, BLEU, chrF, 95% CIs, and human review sync"
    )
    parser.add_argument(
        "--validate-skip-asr", action="store_true",
        help="Skip neural ASR audio decoding during --validate-models (evaluates NMT & KN-EN splits only)"
    )
    parser.add_argument(
        "--export-csv", action="store_true",
        help="Export all datasets (1000 words, 250 words, historical, AATA catalog, NMT) to CSV files in datasets/"
    )
    parser.add_argument(
        "--scrape-wiki", dest="scrape_wiki_limit", nargs="?", const=30, type=int,
        help="Scrape Tulu Wikipedia (tcy.wikipedia.org) to harvest authentic sentences (default limit: 30 articles)"
    )
    parser.add_argument(
        "--scrape-wiktionary", action="store_true",
        help="Scrape Tulu lemmas and definitions from English Wiktionary"
    )
    parser.add_argument(
        "--scrape-all", dest="scrape_all_limit", nargs="?", const=50, type=int,
        help="Harvest internet corpus across Wikipedia & Wiktionary and update master CSV (default: 50 articles)"
    )
    parser.add_argument(
        "--scrape-continuous", action="store_true",
        help="Run autonomous background scraper with O(1) deduplication until target is reached (default target: 50,000)"
    )
    parser.add_argument(
        "--target", type=int, default=50000,
        help="Target records for continuous scraper (default: 50,000)"
    )
    parser.add_argument(
        "--status-corpus", action="store_true",
        help="Display health and deduplication stats of the master corpus"
    )
    parser.add_argument(
        "--transcribe", dest="transcribe_audio", type=str, default=None,
        help="Transcribe spoken Tulu audio file (WAV/MP3/M4A) to Kannada, Tigalari, Latin, and English"
    )
    parser.add_argument(
        "--asr-backend", dest="asr_backend", choices=["whisper", "phonetic"], default="whisper",
        help="ASR backend for --transcribe: 'whisper' (Whisper LoRA, default) or 'phonetic' (256-class Discrete CTC)"
    )
    parser.add_argument(
        "--train-asr", action="store_true",
        help="Fine-tune Whisper with LoRA on paired Tulu acoustic speech samples on Apple Silicon MPS"
    )
    parser.add_argument(
        "--train-phonetic-asr", action="store_true",
        help="Train the lightweight 256-class Discrete Phonetic CTC ASR model on authentic Tulu speech"
    )
    parser.add_argument(
        "--train-samples", type=int, default=50,
        help="Number of paired speech samples to train (default: 50; 0 for all manifest recordings)"
    )
    parser.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs (default: 3)"
    )
    parser.add_argument(
        "-p", "--port", type=int, default=9000,
        help="Port for web server (default: 9000)"
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run comprehensive zero-burden performance & accuracy benchmark"
    )
    parser.add_argument(
        "--benchmark-export", type=str, default=None,
        help="Save benchmark results to Markdown report file"
    )
    parser.add_argument(
        "--segregate-quality", dest="segregate_quality_file", nargs="?", const="tulu_wikipedia_corpus.csv", type=str,
        help="Segregate web-scraped dataset into high-quality and low-quality partitions"
    )
    parser.add_argument(
        "--to-roman", action="store_true",
        help="Convert input text to canonical ASCII Romanization"
    )
    parser.add_argument(
        "--from-roman", dest="from_roman_target", type=str, choices=["kannada", "tigalari"], default=None,
        help="Cosmetically render canonical Romanized input into target script"
    )
    parser.add_argument(
        "--tulu-kn", action="store_true",
        help="Translate Tulu sentence into Romanized Kannada"
    )
    parser.add_argument(
        "--kn-en", action="store_true",
        help="Translate Romanized Kannada sentence into English"
    )
    parser.add_argument(
        "--encode-custom", action="store_true",
        help="Encode input text to standalone custom discrete phonetic integer IDs and compact byte hex"
    )
    parser.add_argument(
        "--decode-custom", dest="decode_custom_target", nargs="?", const="tigalari",
        choices=["tigalari", "kannada", "latin"], default=None,
        help="Decode discrete integer IDs or hex bytes to target script (default: tigalari)"
    )
    parser.add_argument(
        "--custom-stats", action="store_true",
        help="Display memory compression and discrete symbol breakdown for the input text"
    )

    # ── Morphological Analyzer Commands ──
    parser.add_argument(
        "--analyze", dest="analyze_word", type=str, default=None,
        help="Morphologically analyze a Tulu word (e.g. --analyze ಇಲ್ಲಗ್)"
    )
    parser.add_argument(
        "--analyze-sentence", dest="analyze_sent", type=str, default=None,
        help="Morphologically analyze every word in a Tulu sentence"
    )
    parser.add_argument(
        "--lemmatize", dest="lemmatize_word", type=str, default=None,
        help="Lemmatize a Tulu word — strip inflection to recover base form"
    )
    parser.add_argument(
        "--decline", dest="decline_word", type=str, default=None,
        help="Generate full 8-case declension table for a Tulu noun"
    )
    parser.add_argument(
        "--conjugate", dest="conjugate_word", type=str, default=None,
        help="Generate conjugation paradigm for a Tulu verb"
    )

    args = parser.parse_args()

    if args.lookup_word:
        from kannada_tigalari_converter.lexicon.tulu_dictionary import lookup_tulu
        results = lookup_tulu(args.lookup_word)
        if not results:
            print(f"No dictionary entries found for '{args.lookup_word}'.")
        else:
            print(f"--- Tulu Dictionary Results for '{args.lookup_word}' ---")
            for r in results:
                print(f"English       : {r['english']}")
                print(f"Kannada       : {r['kannada_meaning']}")
                print(f"Tulu (Kannada): {r['tulu_kannada']}")
                print(f"Tulu (Tigalari): {r['tulu_tigalari']}")
                print(f"Phonetic      : {r['tulu_latin']}")
                print("-" * 40)
        return

    if args.historical_query is not None:
        from kannada_tigalari_converter.lexicon.historical_dictionary import search_historical_dictionary
        results = search_historical_dictionary(
            args.historical_query,
            domain=args.historical_domain,
            pos=args.historical_pos
        )
        if not results:
            print(f"No historical dictionary entries found for query '{args.historical_query}'.")
        else:
            print(f"--- Basel Mission Historical Tulu Dictionary (1886) [{len(results)} matches] ---")
            for r in results[:25]:
                print(f"[{r['id']}] {r['tulu_kannada']}  |  Tigalari: {r['tulu_tigalari']}  |  Latin: {r['tulu_latin']}")
                print(f"    POS: {r['part_of_speech'].upper()} | Domain: {r['domain']}")
                print(f"    Meaning: {r['english']}")
                print(f"    Source: {r['source']}")
                print("-" * 60)
            if len(results) > 25:
                print(f"... and {len(results) - 25} more entries. Filter with --historical-domain or --historical-pos.")
        return

    if args.aatana_search is not None:
        from kannada_tigalari_converter.scrapers.aatana_library_collector import search_books
        books = search_books(args.aatana_search)
        print(f"--- AATA Digital Book Library (aatana.org/book-library/) [{len(books)} books] ---")
        for b in books[:30]:
            print(f"[{b['id']:3d}] {b['title']}")
            print(f"      PDF: {b['pdf_url']}")
        if len(books) > 30:
            print(f"... and {len(books) - 30} more books. Filter with --list-aatana-books <keyword>")
        print("\nTo extract text with OCR, run:")
        print("  python3 cli.py --ocr-aatana-book <id> --ocr-pages 1,2,3")
        return

    if args.ocr_book_id:
        from kannada_tigalari_converter.scrapers.aatana_library_collector import process_book_to_corpus
        pages = [int(p.strip()) for p in args.ocr_pages.split(",") if p.strip().isdigit()]
        print(f"Fetching and running OCR on AATA book '{args.ocr_book_id}' (pages {pages})...")
        res = process_book_to_corpus(args.ocr_book_id, page_numbers=pages)
        print(f"\nCompleted! Processed {res['pages_processed']} pages. Extracted {res['total_sentences']} clean sentences:")
        print("=" * 65)
        for s in res["sentences"][:10]:
            print(f"[{s['id']:2d}] Kannada : {s['kannada']}")
            print(f"     Tigalari: {s['tigalari']}")
            print(f"     Phonetic: {s['phonetic']}")
            print("-" * 65)
        if len(res["sentences"]) > 10:
            print(f"... and {len(res['sentences']) - 10} more sentences.")
        return

    if args.ocr_all_local:
        from kannada_tigalari_converter.scrapers.aatana_library_collector import extract_all_local_books_to_csv
        print("Running full-book Kannada OCR across all local PDFs in downloads/...")
        res = extract_all_local_books_to_csv()
        print("OCR complete! Sentence counts per CSV:")
        for fname, cnt in res["books"].items():
            print(f"  ✓ {fname}: {cnt} sentences")
        print(f"  Total unique sentences in merged corpus: {res['total_unique_sentences']}")
        return

    if args.train_kn_en:
        from kannada_tigalari_converter.nlp.kn_en_translator import train_kn_en_seq2seq
        print("Training KN-EN Attention Seq2Seq model...")
        res = train_kn_en_seq2seq(epochs=args.epochs if "--epochs" in sys.argv else 40)
        print("Training summary:", res)
        return

    if args.train_nmt:
        from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import TuluNMTTrainer
        print("Training offline Tulu <-> English Neural NMT model...")
        res = TuluNMTTrainer.train(epochs=args.epochs if "--epochs" in sys.argv else 28)
        print("Training summary:", res)
        return

    if args.validate_models:
        from kannada_tigalari_converter.evaluation import run_model_validation
        report = run_model_validation(eval_asr=not args.validate_skip_asr)
        md_path = report.get("artifacts", {}).get("markdown", "reports/model_validation_report.md")
        print(open(md_path, "r", encoding="utf-8").read())
        return

    if args.nmt_benchmark:
        from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import load_nmt_benchmark_corpus
        corpus = load_nmt_benchmark_corpus()
        print(f"--- Tulu-NMT FLORES-200 Benchmark (Narayanan & Aepli, 2024) [{len(corpus.data)} pairs] ---")
        for r in corpus.data:
            print(f"[{r['id']:2d}] English : {r['eng_Latn']}")
            print(f"     Kannada : {r['kan_Knda']}")
            print(f"     Tulu    : {r['tcy_Knda']}")
            print(f"     Tigalari: {r['tcy_Tglr']}")
            print(f"     Phonetic: {r['tcy_Phonetic']}")
            print("-" * 65)
        return

    if args.export_csv:
        from kannada_tigalari_converter.lexicon.export_datasets_to_csv import export_all_csvs
        print("Exporting datasets to CSV...")
        results = export_all_csvs()
        print("Export complete! Saved datasets in datasets/subsets/:")
        for fname, count in results.items():
            print(f"  ✓ {fname:<36} : {count:>5} records")
        return

    if args.scrape_wiki_limit is not None:
        from kannada_tigalari_converter.scrapers.tulu_web_scraper import TuluWikiHarvester
        print(f"Scraping up to {args.scrape_wiki_limit} articles from Tulu Wikipedia...")
        sentences = TuluWikiHarvester.harvest(max_articles=args.scrape_wiki_limit)
        print(f"Harvested {len(sentences)} authentic sentences! Sample:")
        for s in sentences[:5]:
            print(f"[{s['id']}] {s['source']}")
            print(f"  KN: {s['tulu_kannada']}")
            print(f"  TG: {s['tulu_tigalari']}")
            print(f"  PH: {s['tulu_latin']}")
            print("-" * 60)
        return

    if args.scrape_wiktionary:
        from kannada_tigalari_converter.scrapers.tulu_web_scraper import WiktionaryTuluHarvester
        print("Scraping Tulu lemmas from English Wiktionary...")
        lemmas = WiktionaryTuluHarvester.harvest(limit=50)
        print(f"Harvested {len(lemmas)} lemmas:")
        for l in lemmas[:10]:
            print(f"[{l['id']:2d}] KN: {l['tulu_kannada']} | TG: {l['tulu_tigalari']} | PH: {l['tulu_latin']}")
        return

    if args.scrape_all_limit is not None:
        from kannada_tigalari_converter.scrapers.tulu_web_scraper import export_harvested_to_csv
        print(f"Starting comprehensive internet scrape (Wikipedia limit: {args.scrape_all_limit})...")
        res = export_harvested_to_csv(wiki_limit=args.scrape_all_limit)
        print("\nAll datasets updated:")
        for k, v in res.items():
            print(f"  ✓ {k:<38}: {v:>6} records")
        return

    if args.status_corpus:
        from kannada_tigalari_converter.scrapers.data_cleaner import DeduplicatedDataset
        master_csv = os.path.join(DATASETS_DIR, "tulu_master_consolidated_corpus.csv")
        ds = DeduplicatedDataset(filepath=master_csv)
        st = ds.stats()
        print("=" * 65)
        print("  Tulu Master Corpus Health & Deduplication Telemetry")
        print("=" * 65)
        print(f"  Total Clean Records     : {st['total_records']:,}")
        print(f"  Unique Fingerprints     : {st['unique_fingerprints']:,}")
        print(f"  Duplicates Discarded    : {st['duplicates_dropped']:,}")
        print(f"  Invalid / Low Density   : {st['invalid_dropped']:,}")
        print(f"  Master File Path        : {master_csv}")
        return

    if args.scrape_continuous:
        from kannada_tigalari_converter.scrapers.continuous_scraper import ContinuousCorpusHarvester
        harvester = ContinuousCorpusHarvester(target_records=args.target)
        try:
            harvester.run()
        except KeyboardInterrupt:
            print("\n[Harvester] Paused by user. Checkpoint saved. Run again anytime to resume!")
        return

    if args.transcribe_audio:
        if args.asr_backend == "phonetic":
            from kannada_tigalari_converter.asr.tulu_phonetic_asr import TuluPhoneticASRInference
            engine = TuluPhoneticASRInference()
            res = engine.transcribe(args.transcribe_audio)
            print("=" * 65)
            print("  🎙️  Tulu Discrete Phonetic CTC Recognition Output")
            print("=" * 65)
            print(f"  Discrete IDs        : {' '.join(str(c) for c in res['discrete_codes'])}")
            print(f"  Compact Hex Bytes   : {res['discrete_hex']}")
            print(f"  Kannada Transcript  : {res['kannada']}")
            print(f"  Tigalari Unicode 16 : {res['tigalari']}")
            print(f"  Phonetic Latin      : {res['romanized']}")
            print(f"  Inference Latency   : {res['latency_ms']:.1f} ms")
            print(f"  Hardware Engine     : {res['device']}")
        else:
            from kannada_tigalari_converter.asr.tulu_asr_engine import TuluSpeechRecognizer
            recognizer = TuluSpeechRecognizer()
            res = recognizer.transcribe(args.transcribe_audio)
            print("=" * 65)
            print("  🎙️  Tulu Speech-to-Text Recognition Output")
            print("=" * 65)
            print(f"  Kannada Transcript  : {res.kannada}")
            print(f"  Tigalari Unicode 16 : {res.tigalari}")
            print(f"  Phonetic Latin      : {res.latin}")
            print(f"  English Meaning     : {res.english or '(No definition found)'}")
            print(f"  Confidence Score    : {res.confidence * 100:.1f}%")
            print(f"  Inference Latency   : {res.latency_ms:.1f} ms")
            print(f"  Hardware Engine     : {res.device}")
        return

    if args.train_asr:
        from kannada_tigalari_converter.asr.tulu_asr_trainer import train_tulu_asr
        train_tulu_asr(num_samples=args.train_samples, epochs=args.epochs)
        return

    if args.train_phonetic_asr:
        from kannada_tigalari_converter.asr.tulu_phonetic_asr import TuluPhoneticASRTrainer
        trainer = TuluPhoneticASRTrainer()
        ctc_epochs = args.epochs if "--epochs" in sys.argv else 60
        trainer.train(epochs=ctc_epochs)
        return

    # ── Morphological Analyzer Handlers ──
    if args.analyze_word:
        from kannada_tigalari_converter.nlp.tulu_morphology import analyze as morph_analyze
        result = morph_analyze(args.analyze_word)
        print("=" * 65)
        print("  Tulu Morphological Analysis")
        print("=" * 65)
        print(f"  Input    : {result.surface_word} ({result.surface_latin})")
        print(f"  Lemma    : {result.lemma_kannada} ({result.lemma_latin})")
        print(f"  Tigalari : {result.lemma_tigalari}")
        print(f"  POS      : {result.pos.value}")
        print(f"  Tag      : {result.tag_string()}")
        if result.case:
            print(f"  Case     : {result.case.value}")
        if result.tense:
            print(f"  Tense    : {result.tense.value}")
        if result.person:
            print(f"  Person   : {result.person.value}")
        if result.number:
            print(f"  Number   : {result.number.value}")
        if result.mood and result.mood.value != "indicative":
            print(f"  Mood     : {result.mood.value}")
        if result.is_negative:
            print(f"  Negative : Yes")
        if result.english_meaning:
            print(f"  Meaning  : {result.english_meaning}")
        print(f"  Confidence: {result.confidence:.0%}")
        print(f"  Morphemes: {' + '.join(m.tag + '(' + m.latin + ')' for m in result.morphemes)}")
        print("=" * 65)
        return

    if args.analyze_sent:
        from kannada_tigalari_converter.nlp.tulu_morphology import analyze_sentence
        results = analyze_sentence(args.analyze_sent)
        print("=" * 65)
        print("  Tulu Sentence Morphological Analysis")
        print("=" * 65)
        for i, r in enumerate(results, 1):
            print(f"\n  [{i}] {r.surface_word} ({r.surface_latin})")
            print(f"      Lemma: {r.lemma_kannada} | POS: {r.pos.value} | Tag: {r.tag_string()}")
            if r.english_meaning:
                print(f"      Meaning: {r.english_meaning}")
        print("\n" + "=" * 65)
        return

    if args.lemmatize_word:
        from kannada_tigalari_converter.nlp.tulu_morphology import lemmatize
        lemma = lemmatize(args.lemmatize_word)
        print(f"  {args.lemmatize_word} → {lemma}")
        return

    if args.decline_word:
        from kannada_tigalari_converter.nlp.tulu_morphology import decline_noun, Case
        table = decline_noun(args.decline_word)
        print("=" * 70)
        print(f"  Noun Declension: {table.lemma_kannada} ({table.lemma_latin})")
        print("=" * 70)
        for case in Case:
            forms = table.forms[case]
            for f in forms:
                print(f"  {case.value:14s} : {f['kannada']:15s} ({f['latin']:15s}) {f['tigalari']}")
        print("=" * 70)
        return

    if args.conjugate_word:
        from kannada_tigalari_converter.nlp.tulu_morphology import conjugate_verb
        table = conjugate_verb(args.conjugate_word)
        print("=" * 70)
        print(f"  Verb Conjugation: {table.lemma_kannada} ({table.lemma_latin})")
        print("=" * 70)
        for slot in sorted(table.forms):
            f = table.forms[slot]
            print(f"  {slot:12s} : {f['kannada']:15s} ({f['latin']:15s}) {f['tigalari']}")
        if table.irregular_forms:
            print("\n  Known Irregular Forms:")
            for slot, f in sorted(table.irregular_forms.items()):
                print(f"  {slot:12s} : {f['kannada']:15s} ({f['latin']:15s}) {f['tigalari']}")
        print("=" * 70)
        return

    if args.benchmark:
        from kannada_tigalari_converter.benchmark import TuluBenchmarkSuite
        TuluBenchmarkSuite.run_all(export_markdown=args.benchmark_export)
        return

    if args.segregate_quality_file:
        from kannada_tigalari_converter.nlp.dataset_quality_segregator import DatasetQualitySegregator
        input_path = resolve_dataset_path(args.segregate_quality_file, prefer_subsets=True)
        high_out = os.path.join(SUBSETS_DIR, "tulu_web_corpus_high_quality.csv")
        low_out = os.path.join(SUBSETS_DIR, "tulu_web_corpus_low_quality.csv")
        seg = DatasetQualitySegregator()
        stats = seg.segregate_file(input_path, high_out, low_out)
        print("=" * 65)
        print("  TULU WEB CORPUS QUALITY SEGREGATION RESULTS")
        print("=" * 65)
        print(f"  Input File               : {input_path}")
        print(f"  Total Records Examined   : {stats['total_records']:,}")
        print(f"  ⭐ High-Quality Dataset : {stats['high_quality_count']:,} ({stats['high_quality_percent']}%)")
        print(f"  ⚠️  Low-Quality Quarantined: {stats['low_quality_count']:,} ({100 - stats['high_quality_percent']:.2f}%)")
        print(f"  Average Quality Score    : {stats['avg_quality_score']:.2f} / 1.00")
        print(f"  High-Quality Output      : {high_out}")
        print(f"  Low-Quality Output       : {low_out}")
        print("=" * 65)
        return

    if args.to_roman:
        if not args.text:
            print("Error: Please provide text to romanize.")
            sys.exit(1)
        from kannada_tigalari_converter.lexicon.romanization_scheme import to_canonical_roman
        print(to_canonical_roman(args.text))
        return

    if args.from_roman_target:
        if not args.text:
            print("Error: Please provide Romanized text to render.")
            sys.exit(1)
        from kannada_tigalari_converter.lexicon.romanization_scheme import from_canonical_roman
        print(from_canonical_roman(args.text, to_script=args.from_roman_target))
        return

    if args.tulu_kn:
        if not args.text:
            print("Error: Please provide Tulu text to translate.")
            sys.exit(1)
        from kannada_tigalari_converter.nlp.sentence_translator import FullSentenceTranslator
        res = FullSentenceTranslator.translate_tulu_to_kannada(args.text)
        print("=" * 65)
        print("  Tulu -> Kannada (Romanized MT Pipeline)")
        print("=" * 65)
        print(f"  Tulu (Romanized)   : {res.tulu_romanized}")
        print(f"  Kannada (Romanized): {res.kannada_romanized}")
        print(f"  Cosmetic Script    : {res.tulu_kannada}")
        print("=" * 65)
        return

    if args.kn_en:
        if not args.text:
            print("Error: Please provide Kannada text to translate.")
            sys.exit(1)
        from kannada_tigalari_converter.nlp.kn_en_translator import KannadaEnglishTranslator
        trans = KannadaEnglishTranslator()
        out = trans.translate(args.text)
        print("=" * 65)
        print("  Kannada (Romanized) -> English MT")
        print("=" * 65)
        print(f"  Input  : {args.text}")
        print(f"  English: {out}")
        print("=" * 65)
        return

    if args.encode_custom:
        if not args.text:
            print("Error: Please provide text to encode into custom phonetic codes.")
            sys.exit(1)
        from kannada_tigalari_converter.core.tulu_phonetic_codec import TuluPhoneticCodec
        codes = TuluPhoneticCodec.encode(args.text)
        byte_arr = TuluPhoneticCodec.to_bytes(codes)
        ratio = TuluPhoneticCodec.compression_ratio(args.text)
        print("=" * 65)
        print("  Tulu Custom Phonetic Codec — Discrete Integer Encoding")
        print("=" * 65)
        print(f"  Input Text         : {args.text}")
        print(f"  Discrete IDs       : {' '.join(str(c) for c in codes)}")
        print(f"  Total Symbols      : {len(codes)}")
        print(f"  Compact Hex Bytes  : {byte_arr.hex(' ')}")
        print(f"  Raw UTF-8 Bytes    : {len(args.text.encode('utf-8'))} bytes")
        print(f"  Memory Compression : {ratio}x fewer bytes vs UTF-8")
        print("=" * 65)
        return

    if args.decode_custom_target is not None:
        if not args.text:
            print("Error: Please provide discrete IDs (e.g. '50 30 65 102') or hex bytes to decode.")
            sys.exit(1)
        from kannada_tigalari_converter.core.tulu_phonetic_codec import TuluPhoneticCodec
        clean_input = args.text.strip()
        tokens = clean_input.replace(",", " ").split()
        if tokens and all(len(t) == 2 and all(c in "0123456789abcdefABCDEF" for c in t) for t in tokens):
            codes = list(bytes.fromhex("".join(tokens)))
        else:
            codes = [int(t) for t in tokens if t.isdigit()]

        decoded = TuluPhoneticCodec.decode(codes, target_format=args.decode_custom_target)
        print(decoded)
        return

    if args.custom_stats:
        if not args.text:
            print("Error: Please provide text to analyze.")
            sys.exit(1)
        from kannada_tigalari_converter.core.tulu_phonetic_codec import TuluPhoneticCodec, CODE_TO_NAME
        codes = TuluPhoneticCodec.encode(args.text)
        ratio = TuluPhoneticCodec.compression_ratio(args.text)
        utf8_len = len(args.text.encode("utf-8"))
        print("=" * 65)
        print("  Tulu Discrete Phonetic Tokenizer & Codec Diagnostics")
        print("=" * 65)
        print(f"  Input Text         : {args.text}")
        print(f"  Symbol Count       : {len(codes)}")
        print(f"  Custom Bytes       : {len(codes)} bytes (1 byte/token)")
        print(f"  UTF-8 Bytes        : {utf8_len} bytes")
        print(f"  Compression Ratio  : {ratio}x")
        print("  -------------------------------------------------------------")
        print("  Symbol Stream Breakdown:")
        for idx, c in enumerate(codes):
            name = CODE_TO_NAME.get(c, "UNKNOWN")
            print(f"    [{idx:02d}] ID {c:3d} (0x{c:02X}) -> {name}")
        print("=" * 65)
        return

    if args.web:
        launch_web(port=args.port)
        return

    if args.interactive:
        run_interactive(from_script=args.from_script, to_script=args.to_script, debug=args.debug)
        return

    if not args.text:
        parser.print_help()
        sys.exit(1)

    from_script = args.from_script
    to_script = args.to_script

    if args.reverse:
        detected = detect_script(args.text)
        if detected in ("tigalari", "tigalari_custom"):
            from_script, to_script = detected, "kannada"
        elif detected == "kannada":
            from_script, to_script = "kannada", "latin"
        else:
            from_script, to_script = "latin", "tigalari"

    out = transliterate(args.text, from_script=from_script, to_script=to_script, script_mode=args.script_mode)
    print(out)

    if args.debug:
        print("\nUnicode Code Points:")
        for ch, cp in inspect_codepoints(out):
            print(f"  {ch} -> {cp}")


if __name__ == '__main__':
    main()
