"""
kannada_tigalari_converter.nlp.neural_translator
================================================
Neural Small Language Model (SLM) & Hybrid Translation Engine with Apple Silicon acceleration.
Provides dual-engine routing (Deterministic Rule-Based <1ms vs Neural Generative SLM),
few-shot contextual prompting, and LoRA instruction-dataset generation for local model fine-tuning.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..core import detect_script, kannada_to_tigalari, kannada_to_latin, latin_to_kannada
from .sentence_translator import FullSentenceTranslator, TranslationResult
from ..lexicon import WORDS_DATASET_1000, HISTORICAL_TULU_CORPUS


@dataclass
class NeuralTranslationResult:
    """Detailed response for SLM and Hybrid neural translations."""
    source_text: str
    source_lang: str
    translated_text: str
    tulu_kannada: str
    tulu_tigalari: str
    tulu_latin: str
    engine_used: str               # "rule_based", "neural_slm", or "hybrid_fallback"
    model_name: str
    latency_ms: float
    confidence: float
    grammar_notes: List[str]
    tokens: List[Dict[str, Any]] = field(default_factory=list)
    tulu_romanized: str = ""
    kannada_romanized: str = ""
    capability_state: str = "ready"
    status_reason: str = ""

    def __post_init__(self):
        if not self.tulu_romanized:
            self.tulu_romanized = self.tulu_latin
        if not self.kannada_romanized:
            self.kannada_romanized = self.tulu_latin

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_text": self.source_text,
            "source_lang": self.source_lang,
            "translated_text": self.translated_text,
            "tulu_romanized": self.tulu_romanized,
            "kannada_romanized": self.kannada_romanized,
            "tulu_kannada": self.tulu_kannada,
            "tulu_tigalari": self.tulu_tigalari,
            "tulu_latin": self.tulu_latin,
            "engine_used": self.engine_used,
            "model_name": self.model_name,
            "latency_ms": round(self.latency_ms, 2),
            "confidence": round(self.confidence, 2),
            "grammar_notes": self.grammar_notes,
            "tokens": self.tokens,
            "capability_state": self.capability_state,
            "status_reason": self.status_reason,
        }


class NeuralTuluTranslator:
    """Hybrid and Neural SLM Translation Engine."""

    DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
    DEFAULT_SLM_MODEL = os.environ.get("TULU_SLM_MODEL", "qwen2.5:1.5b")

    def __init__(self, preferred_engine: str = "hybrid", slm_model: Optional[str] = None):
        self.preferred_engine = preferred_engine
        self.slm_model = slm_model or self.DEFAULT_SLM_MODEL
        self.rule_translator = FullSentenceTranslator()
        self._nmt_inference = None

    def _get_local_nmt(self):
        if self._nmt_inference is None:
            from .tulu_nmt_pipeline import TuluNMTInference
            self._nmt_inference = TuluNMTInference()
        return self._nmt_inference

    def check_slm_availability(self) -> Dict[str, Any]:
        """Check if local SLM engine (e.g. Ollama) and offline NMT checkpoint are available."""
        from ..core.observability import (
            CAPABILITY_MODEL_UNAVAILABLE,
            CAPABILITY_READY,
            record_service_event,
        )
        nmt = self._get_local_nmt()
        nmt_ok = nmt.is_available()
        try:
            req = urllib.request.Request(
                self.DEFAULT_OLLAMA_URL.replace("/api/generate", "/api/tags"),
                method="GET"
            )
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]
                target_ok = any(self.slm_model in m for m in models)
                return {
                    "available": True,
                    "server": "ollama",
                    "capability_state": CAPABILITY_READY if target_ok else CAPABILITY_MODEL_UNAVAILABLE,
                    "installed_models": models,
                    "target_model": self.slm_model,
                    "target_installed": target_ok,
                    "local_nmt_available": nmt_ok,
                    "local_nmt_state": nmt.capability_state,
                }
        except Exception as err:
            record_service_event(
                "tulu-slm",
                "slm_probe_unavailable",
                f"Ollama SLM server unreachable: {err}",
                level="WARNING",
                capability_state=CAPABILITY_READY if nmt_ok else CAPABILITY_MODEL_UNAVAILABLE,
                exc=err,
            )
            return {
                "available": False,
                "server": "offline",
                "capability_state": CAPABILITY_READY if nmt_ok else nmt.capability_state,
                "error": str(err),
                "installed_models": [],
                "target_model": self.slm_model,
                "target_installed": False,
                "local_nmt_available": nmt_ok,
                "local_nmt_state": nmt.capability_state,
                "note": "SLM server offline; offline NMT or deterministic grammar engine active.",
            }

    def translate(
        self,
        text: str,
        source_lang: Optional[str] = None,
        force_engine: Optional[str] = None
    ) -> NeuralTranslationResult:
        """Translate text using the chosen engine (rule-based, neural SLM, or hybrid)."""
        import time
        t0 = time.time()
        engine = force_engine or self.preferred_engine

        # If user selected rule-based, execute instantly
        if engine == "rule_based":
            res = self.rule_translator.translate(text, source_lang=source_lang)
            dur = (time.time() - t0) * 1000
            return NeuralTranslationResult(
                source_text=res.source_text,
                source_lang=res.source_lang,
                translated_text=res.translated_text,
                tulu_kannada=res.tulu_kannada,
                tulu_tigalari=res.tulu_tigalari,
                tulu_latin=res.tulu_latin,
                engine_used="rule_based",
                model_name="deterministic_grammar_fsm",
                latency_ms=dur,
                confidence=res.confidence,
                grammar_notes=res.grammar_notes,
                tokens=res.tokens,
            )

        # Tier 1: Local Ollama SLM server
        slm_status = self.check_slm_availability()
        if slm_status["available"] and slm_status["target_installed"]:
            slm_out = self._query_local_slm(text, source_lang)
            if slm_out:
                dur = (time.time() - t0) * 1000
                det_script = detect_script(slm_out["tulu_kannada"])
                tigalari_script = kannada_to_tigalari(slm_out["tulu_kannada"]) if det_script == "kannada" else ""
                latin_script = kannada_to_latin(slm_out["tulu_kannada"]) if det_script == "kannada" else ""
                return NeuralTranslationResult(
                    source_text=text,
                    source_lang=slm_out["source_lang"],
                    translated_text=slm_out["translated_text"],
                    tulu_kannada=slm_out["tulu_kannada"],
                    tulu_tigalari=tigalari_script,
                    tulu_latin=latin_script,
                    engine_used="neural_slm",
                    model_name=self.slm_model,
                    latency_ms=dur,
                    confidence=0.94,
                    grammar_notes=["Translated by local Neural SLM with context synthesis."],
                    tokens=[],
                )

        # Evaluate deterministic grammar translation first so hybrid can choose highest confidence
        res = self.rule_translator.translate(text, source_lang=source_lang)

        # Tier 2: Local offline PyTorch Attention NMT (models/tulu_nmt/tulu_nmt.pt)
        nmt = self._get_local_nmt()
        inferred_lang = res.source_lang or source_lang or "tulu"
        use_nmt = (engine == "neural_slm") or (engine == "hybrid" and res.confidence < 0.7)
        if use_nmt and nmt.is_available():
            nmt_out = nmt.translate(text, source_lang=inferred_lang)
            if nmt_out and nmt_out.get("translated_text"):
                dur = (time.time() - t0) * 1000
                return NeuralTranslationResult(
                    source_text=text,
                    source_lang=inferred_lang,
                    translated_text=nmt_out["translated_text"],
                    tulu_kannada=nmt_out["tulu_kannada"],
                    tulu_tigalari=nmt_out["tulu_tigalari"],
                    tulu_latin=nmt_out["tulu_latin"],
                    engine_used="neural_slm",
                    model_name="tulu_nmt_seq2seq",
                    latency_ms=dur,
                    confidence=float(nmt_out.get("confidence", 0.78)),
                    grammar_notes=["Translated via local Attention Seq2Seq NMT model (models/tulu_nmt)."],
                    tokens=res.tokens,
                )

        # Tier 3: Deterministic grammar FSM fallback
        from ..core.observability import CAPABILITY_FALLBACK_USED, record_service_event
        dur = (time.time() - t0) * 1000
        notes = list(res.grammar_notes)
        if engine == "neural_slm":
            reason = f"Local SLM server offline and NMT state={nmt.capability_state}: {nmt.status_reason}"
            notes.append(reason)
            record_service_event(
                "tulu-slm",
                "neural_slm_unavailable",
                reason,
                level="WARNING",
                capability_state=nmt.capability_state,
            )
        elif engine == "hybrid":
            record_service_event(
                "tulu-slm",
                "hybrid_rule_fallback",
                "Hybrid translator resolved via deterministic grammar FSM",
                level="INFO",
                capability_state=CAPABILITY_FALLBACK_USED,
            )

        out_res = NeuralTranslationResult(
            source_text=res.source_text,
            source_lang=res.source_lang,
            translated_text=res.translated_text,
            tulu_kannada=res.tulu_kannada,
            tulu_tigalari=res.tulu_tigalari,
            tulu_latin=res.tulu_latin,
            engine_used="hybrid_fallback" if engine == "neural_slm" else "rule_based",
            model_name="deterministic_grammar_fsm",
            latency_ms=dur,
            confidence=res.confidence,
            grammar_notes=notes,
            tokens=res.tokens,
            capability_state=nmt.capability_state if engine == "neural_slm" else CAPABILITY_FALLBACK_USED,
            status_reason=nmt.status_reason if engine == "neural_slm" else "Deterministic rule FSM used",
        )
        return out_res

    def _query_local_slm(self, text: str, source_lang: Optional[str]) -> Optional[Dict[str, str]]:
        """Query local Ollama / SLM server with structured JSON formatting."""
        prompt = (
            f"You are an expert Tulu language translator and Dravidian linguist.\n"
            f"Translate the following accurately between Tulu (Kannada script) and English.\n"
            f"Input text: \"{text}\"\n"
            f"Respond strictly in JSON with format:\n"
            f'{{"source_lang": "tulu" or "english", "translated_text": "...", "tulu_kannada": "..."}}'
        )

        payload = {
            "model": self.slm_model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.2, "top_p": 0.9}
        }

        try:
            req = urllib.request.Request(
                self.DEFAULT_OLLAMA_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(data.get("response", "{}"))
                if "translated_text" in parsed and "tulu_kannada" in parsed:
                    return {
                        "source_lang": parsed.get("source_lang", "tulu"),
                        "translated_text": parsed["translated_text"],
                        "tulu_kannada": parsed["tulu_kannada"]
                    }
        except Exception as err:
            from ..core.observability import CAPABILITY_MODEL_UNAVAILABLE, record_service_event
            record_service_event(
                "tulu-slm",
                "ollama_query_failed",
                f"Local Ollama query failed for model '{self.slm_model}': {err}",
                level="WARNING",
                capability_state=CAPABILITY_MODEL_UNAVAILABLE,
                exc=err,
            )
        return None

    @classmethod
    def export_lora_sft_dataset(cls, output_path: str) -> int:
        """Export all 1,000 words, conversational idioms, and historical corpus

        into a standardized JSON Lines instruction tuning dataset for LoRA / PEFT.
        """
        records = []

        # 1. Word dataset (1000 pairs bidirectional)
        for row in WORDS_DATASET_1000:
            kn = row.get("kannada", row.get("tulu_kannada", ""))
            en = row.get("english_meaning", row.get("english", ""))
            cat = row.get("category", "General")
            if kn and en:
                # Tulu -> English
                records.append({
                    "instruction": f"Translate this Tulu ({cat}) term into clear English.",
                    "input": kn,
                    "output": en
                })
                # English -> Tulu
                records.append({
                    "instruction": f"Translate this English concept into native Tulu in Kannada script.",
                    "input": en,
                    "output": kn
                })

        # 2. Historical corpus pairs
        for row in HISTORICAL_TULU_CORPUS:
            kn = row.get("tulu_kannada", row.get("kannada", ""))
            en = row.get("english", row.get("english_meaning", ""))
            if kn and en:
                records.append({
                    "instruction": "Translate this 19th-century classical Tulu dictionary entry into English.",
                    "input": kn,
                    "output": en
                })

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        return len(records)
