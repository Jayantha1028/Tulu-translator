"""
Tulu Speech-to-Text (ASR) Engine & Multi-Script Generation
==========================================================
End-to-end Speech Recognition for Tulu Language (*ISO 639-3: tcy*).
Transcribes spoken audio into:
1. Kannada Script (contemporary standard orthography)
2. Tulu-Tigalari Script (Unicode 16.0 native historical script)
3. Latin Phonetic Transliteration (Baraha / ITRANS standard)
4. English Translation (bilingual contextual translation)

Hardware Acceleration:
- Apple Silicon M-Series (M1/M2/M3/M4) via Metal Performance Shaders (`mps`)
- Nvidia GPUs via CUDA (`cuda`)
- Universal CPU Fallback (`cpu`)
"""

import os
import sys
import time
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Union, Any, BinaryIO, Tuple
import numpy as np

# Ensure project imports
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
ROOT_DIR = os.path.dirname(PARENT_DIR)
for p in (CURRENT_DIR, PARENT_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from ..core.paths import MODELS_DIR
from ..core.observability import (
    CAPABILITY_DEPENDENCY_MISSING,
    CAPABILITY_ERROR,
    CAPABILITY_FALLBACK_USED,
    CAPABILITY_MODEL_UNAVAILABLE,
    CAPABILITY_READY,
    record_service_event,
)
from .tulu_audio_pipeline import AudioPreprocessor
from ..core.kannada_tigalari import kannada_to_tigalari, tigalari_to_kannada
from ..core.tulu_phonetic import kannada_to_latin, latin_to_kannada
from ..core.transliterator import detect_script
from ..lexicon.tulu_dictionary import lookup_tulu
from ..lexicon.words_dataset_1000 import WORDS_DATASET_1000
from ..nlp.tulu_morphology import analyze as morph_analyze

try:
    import torch
except ImportError:
    torch = None

try:
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
except ImportError:
    WhisperProcessor = None
    WhisperForConditionalGeneration = None


@dataclass
class TuluASRResult:
    """Complete multi-script speech recognition result."""
    kannada: str                   # Recognized Kannada script (cosmetic render)
    tigalari: str                  # Official Unicode 16.0 Tigalari script (cosmetic render)
    latin: str                     # Canonical ASCII Romanized transcription
    english: str                   # Contextual English translation / meaning
    confidence: float              # Mean selected-token probability, not calibrated accuracy
    latency_ms: float              # Processing time in milliseconds
    device: str                    # Hardware device used (mps, cuda, cpu)
    audio_duration_sec: float      # Duration of input audio in seconds
    romanized: str = ""            # Explicit canonical ASCII romanization
    discrete_codes: Optional[List[int]] = None  # Discrete integer IDs (0-255)
    discrete_hex: str = ""         # Compact hex byte representation
    capability_state: str = CAPABILITY_READY
    status_reason: str = ""

    def __post_init__(self):
        if not self.romanized:
            self.romanized = self.latin
        if self.discrete_codes is None:
            from kannada_tigalari_converter.core.tulu_phonetic_codec import TuluPhoneticCodec
            self.discrete_codes = TuluPhoneticCodec.encode(self.kannada or self.latin)
        if not self.discrete_hex and self.discrete_codes:
            self.discrete_hex = bytes(self.discrete_codes).hex(" ")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "romanized": self.romanized,
            "kannada": self.kannada,
            "tigalari": self.tigalari,
            "latin": self.latin,
            "english": self.english,
            "discrete_codes": self.discrete_codes or [],
            "discrete_hex": self.discrete_hex,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 2),
            "device": self.device,
            "audio_duration_sec": round(self.audio_duration_sec, 2),
            "capability_state": self.capability_state,
            "status_reason": self.status_reason,
        }


class TuluSpeechRecognizer:
    """
    Main Speech-to-Text inference engine for Tulu.
    Integrates acoustic feature extraction, neural/acoustic decoding,
    and instantaneous multi-script translation.
    """

    def __init__(
        self,
        model_name_or_path: str = "openai/whisper-tiny",
        device: Optional[str] = None,
        asr_backend: str = "whisper",
    ):
        self.model_name = model_name_or_path
        self.device = self._select_device(device)
        self.asr_backend = asr_backend if asr_backend in ("whisper", "phonetic", "auto") else "whisper"
        self.model = None
        self.processor = None
        self.phonetic_engine = None
        self.capability_state: str = CAPABILITY_MODEL_UNAVAILABLE
        self.status_reason: str = "ASR engine not initialized"

        self._init_engine()

    def is_ready(self) -> bool:
        """Return True when the requested ASR backend has an active acoustic/neural model."""
        if self.asr_backend == "phonetic":
            return self.phonetic_engine is not None and getattr(self.phonetic_engine, "model", None) is not None
        if self.asr_backend == "auto":
            phon_ok = self.phonetic_engine is not None and getattr(self.phonetic_engine, "model", None) is not None
            return self.model is not None or phon_ok
        return self.model is not None and self.processor is not None

    def get_capability_status(self) -> Dict[str, Any]:
        """Return explicit ASR backend load and capability status."""
        return {
            "ready": self.is_ready(),
            "backend": self.asr_backend,
            "capability_state": self.capability_state,
            "reason": self.status_reason,
            "device": self.device,
            "whisper_loaded": self.model is not None and self.processor is not None,
            "phonetic_loaded": self.phonetic_engine is not None and getattr(self.phonetic_engine, "model", None) is not None,
        }

    def _select_device(self, preferred: Optional[str]) -> str:
        """Auto-detects fastest hardware acceleration (Apple Silicon MPS > CUDA > CPU)."""
        if preferred:
            return preferred
        if torch is not None:
            if torch.backends.mps.is_available() and torch.backends.mps.is_built():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        return "cpu"

    def _init_engine(self):
        """Initializes acoustic and neural model components."""
        # Cap PyTorch intra-op threads to prevent CPU overheating
        if torch is not None:
            try:
                torch.set_num_threads(2)
            except Exception as err:
                record_service_event("tulu-asr", "thread_cap_skipped", "Unable to cap PyTorch CPU threads", level="WARNING", exc=err)

        phon_reason = ""
        # Load lightweight 256-class Discrete Phonetic CTC backend when requested or in auto mode
        if self.asr_backend in ("phonetic", "auto"):
            try:
                from .tulu_phonetic_asr import TuluPhoneticASRInference
                phon_ckpt = os.path.join(ROOT_DIR, "models", "tulu_phonetic_ctc", "tulu_phonetic_asr.pt")
                if os.path.isfile(phon_ckpt):
                    eng = TuluPhoneticASRInference(model_path=phon_ckpt, device=self.device)
                    if getattr(eng, "model", None) is not None:
                        self.phonetic_engine = eng
                    else:
                        phon_reason = eng.status_reason or "Phonetic CTC model unavailable"
                else:
                    phon_reason = f"Phonetic CTC checkpoint missing at {phon_ckpt}"
                    record_service_event(
                        "tulu-asr",
                        "phonetic_checkpoint_missing",
                        phon_reason,
                        level="WARNING",
                        capability_state=CAPABILITY_MODEL_UNAVAILABLE,
                    )
            except Exception as err:
                phon_reason = f"Phonetic CTC load failed: {err}"
                record_service_event(
                    "tulu-asr",
                    "phonetic_load_failed",
                    phon_reason,
                    level="ERROR",
                    capability_state=CAPABILITY_MODEL_UNAVAILABLE,
                    exc=err,
                )
            if self.asr_backend == "phonetic":
                if self.phonetic_engine is not None:
                    self.capability_state = CAPABILITY_READY
                    self.status_reason = "Discrete Phonetic CTC model loaded"
                else:
                    self.capability_state = CAPABILITY_DEPENDENCY_MISSING if torch is None else CAPABILITY_MODEL_UNAVAILABLE
                    self.status_reason = phon_reason or "PyTorch dependency missing for Phonetic CTC"
                return

        whisper_reason = ""
        lora_fallback_note = ""
        # Load Hugging Face Whisper model if available
        if WhisperForConditionalGeneration is None or torch is None:
            whisper_reason = "Required ML dependencies (torch and/or transformers) are not installed"
            record_service_event(
                "tulu-asr",
                "whisper_dependency_missing",
                whisper_reason,
                level="ERROR",
                capability_state=CAPABILITY_DEPENDENCY_MISSING,
            )
        else:
            try:
                # Load processor & model in float32 / float16
                torch_device = torch.device(self.device)
                dtype = torch.float32 if self.device == "cpu" else torch.float16
                self.processor = WhisperProcessor.from_pretrained(self.model_name)
                self.model = WhisperForConditionalGeneration.from_pretrained(
                    self.model_name,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                ).to(torch_device)

                # Only use an adapter with a usable recorded validation score.
                lora_dir = os.path.join(ROOT_DIR, "models", "tulu_whisper_lora")
                if os.path.isdir(lora_dir) and os.path.isfile(os.path.join(lora_dir, "adapter_config.json")):
                    summary_path = os.path.join(lora_dir, "training_summary.json")
                    adapter_wer = self._read_adapter_wer(summary_path)

                    if self._adapter_wer_is_usable(adapter_wer):
                        try:
                            from peft import PeftModel
                            peft_model = PeftModel.from_pretrained(self.model, lora_dir)
                            # Merging LoRA weights fixes Transformers 5.x EncoderDecoderCache mismatch
                            # and eliminates adapter runtime overhead.
                            self.model = peft_model.merge_and_unload()
                            print(f"[Tulu ASR] Activated validated Tulu LoRA adapter (WER {adapter_wer:.3f})")
                        except Exception as err:
                            lora_fallback_note = f"Base Whisper loaded without LoRA adapter ({err})"
                            record_service_event(
                                "tulu-asr",
                                "whisper_lora_fallback",
                                lora_fallback_note,
                                level="WARNING",
                                capability_state=CAPABILITY_FALLBACK_USED,
                                exc=err,
                            )
                    else:
                        lora_fallback_note = f"Ignored Whisper LoRA adapter with invalid/missing validation WER ({adapter_wer!r})"
                        record_service_event(
                            "tulu-asr",
                            "whisper_lora_rejected",
                            lora_fallback_note,
                            level="WARNING",
                            capability_state=CAPABILITY_FALLBACK_USED,
                        )

                generation_config = getattr(self.model, "generation_config", None)
                if generation_config is not None:
                    if hasattr(generation_config, "forced_decoder_ids"):
                        generation_config.forced_decoder_ids = None
                    if hasattr(generation_config, "max_length"):
                        generation_config.max_length = None

                self.model.eval()
                print(f"[Tulu ASR] Loaded neural Whisper engine '{self.model_name}' on device '{self.device}'")
            except Exception as e:
                self.model = None
                self.processor = None
                whisper_reason = f"Whisper model load failed: {e}"
                record_service_event(
                    "tulu-asr",
                    "whisper_load_failed",
                    whisper_reason,
                    level="ERROR",
                    capability_state=CAPABILITY_MODEL_UNAVAILABLE,
                    exc=e,
                )

        if self.model is not None:
            self.capability_state = CAPABILITY_FALLBACK_USED if lora_fallback_note else CAPABILITY_READY
            self.status_reason = lora_fallback_note or "Whisper ASR engine loaded"
        elif self.asr_backend == "auto" and self.phonetic_engine is not None:
            self.capability_state = CAPABILITY_FALLBACK_USED
            self.status_reason = f"Whisper unavailable ({whisper_reason}); using Phonetic CTC fallback"
            record_service_event(
                "tulu-asr",
                "asr_fallback_used",
                self.status_reason,
                level="WARNING",
                capability_state=CAPABILITY_FALLBACK_USED,
            )
        elif WhisperForConditionalGeneration is None or torch is None:
            self.capability_state = CAPABILITY_DEPENDENCY_MISSING
            self.status_reason = whisper_reason
        else:
            self.capability_state = CAPABILITY_MODEL_UNAVAILABLE
            self.status_reason = whisper_reason or phon_reason or "No ASR model available"

    def transcribe(
        self,
        audio_source: Union[str, bytes, np.ndarray, BinaryIO],
        sr: Optional[int] = None,
    ) -> TuluASRResult:
        """
        Transcribes speech audio into Kannada, Tigalari, Latin, and English.
        """
        start_time = time.time()

        # 1. Audio Preprocessing
        audio = AudioPreprocessor.load_audio(audio_source, sr=sr)
        duration_sec = len(audio) / AudioPreprocessor.TARGET_SR
        audio_trimmed = AudioPreprocessor.trim_silence(audio)

        # 2. Decoding
        kannada_text = ""
        confidence = 0.0
        preset_codes: Optional[List[int]] = None
        tx_state = self.capability_state
        tx_reason = self.status_reason

        # Option A: Discrete Phonetic CTC Backend when explicitly requested
        if self.asr_backend == "phonetic" and self.phonetic_engine is not None:
            phon_res = self.phonetic_engine.transcribe(audio_trimmed)
            kannada_text = phon_res.get("kannada") or phon_res.get("romanized") or ""
            preset_codes = phon_res.get("discrete_codes") or None
            confidence = float(phon_res.get("confidence", 0.75))

        # Option B: Neural Whisper Decoding if loaded
        elif self.model is not None and self.processor is not None and torch is not None:
            try:
                torch_device = torch.device(self.device)
                dtype = torch.float32 if self.device == "cpu" else torch.float16

                inputs = self.processor(
                    audio_trimmed,
                    sampling_rate=AudioPreprocessor.TARGET_SR,
                    return_tensors="pt"
                )
                input_features = inputs.input_features.to(torch_device, dtype=dtype)

                gen_kwargs = dict(
                    input_features=input_features,
                    language="kannada",
                    task="transcribe",
                    max_new_tokens=64,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                with torch.no_grad():
                    try:
                        generated = self.model.generate(**gen_kwargs)
                    except AttributeError:
                        # Safe fallback for unmerged PEFT adapters under Transformers 5.x
                        generated = self.model.generate(**gen_kwargs, use_cache=False)

                    kannada_text = self.processor.batch_decode(
                        generated.sequences,
                        skip_special_tokens=True
                    )[0].strip()
                    confidence = self._generation_confidence(generated)

                    # Clean up GPU buffers immediately to keep system cool
                    if self.device == "mps" and hasattr(torch, "mps"):
                        torch.mps.empty_cache()
            except Exception as e:
                tx_state = CAPABILITY_ERROR
                tx_reason = f"Whisper decode failed: {e}"
                record_service_event(
                    "tulu-asr",
                    "whisper_decode_failed",
                    tx_reason,
                    level="ERROR",
                    capability_state=CAPABILITY_ERROR,
                    exc=e,
                )

        # Option C: In auto mode only, fall back to Phonetic CTC if Whisper yielded nothing
        if not kannada_text and self.asr_backend == "auto" and self.phonetic_engine is not None:
            phon_res = self.phonetic_engine.transcribe(audio_trimmed)
            kannada_text = phon_res.get("kannada") or phon_res.get("romanized") or ""
            preset_codes = phon_res.get("discrete_codes") or None
            confidence = float(phon_res.get("confidence", 0.5))
            tx_state = CAPABILITY_FALLBACK_USED
            tx_reason = tx_reason or "Used Phonetic CTC fallback after empty Whisper output"
            record_service_event(
                "tulu-asr",
                "asr_phonetic_fallback_used",
                tx_reason,
                level="WARNING",
                capability_state=CAPABILITY_FALLBACK_USED,
            )

        if not self.is_ready() and not kannada_text:
            tx_state = self.capability_state or CAPABILITY_MODEL_UNAVAILABLE
            tx_reason = self.status_reason or "Requested ASR model is unavailable"
            confidence = 0.0
        elif not kannada_text:
            confidence = 0.0

        # 3. Canonical Script Normalization (ensures Kannada script for all downstream conversions)
        raw_script = detect_script(kannada_text)
        if raw_script == "latin":
            canonical_kn = latin_to_kannada(kannada_text)
            if canonical_kn:
                kannada_text = canonical_kn
        elif raw_script == "tigalari":
            kannada_text = tigalari_to_kannada(kannada_text)
        canonical_recognition = kannada_text

        # 4. Smart Lexical Snapping (Phoneme Intent Detection & Word Alignment)
        english_trans = ""
        dict_matches = lookup_tulu(kannada_text)

        test_latin = kannada_to_latin(kannada_text).lower().strip()

        # Step 0: Phonemic Intent Detection for Common Spoken Tulu Greetings & Sentences
        import re
        s_clean = test_latin.replace(" ", "")
        
        # Detect "ಮಾತೆರೆಗ್ಲಾ ಸೊಲ್ಮೆಲು" (Mataregla solmelu)
        has_mater = bool(re.search(r"(mat|met|maath|maat|maather)", s_clean))
        has_solmelu = bool(re.search(r"(sol|sul|mel|mul|nul|nule|ulu)", s_clean))
        if has_mater and has_solmelu:
            kannada_text = "ಮಾತೆರೆಗ್ಲಾ ಸೊಲ್ಮೆಲು"
            english_trans = "Warm heart greetings unto all! (Tulu)"
        elif bool(re.search(r"(namas|namash|namak|namsk)", s_clean)):
            kannada_text = "ನಮಸ್ಕಾರ"
            english_trans = "Hello / Respectful greeting"
        elif bool(re.search(r"(solm|sulm|solmelu)", s_clean)) and len(s_clean) <= 10:
            kannada_text = "ಸೊಲ್ಮೆಲು"
            english_trans = "Thank you / Greetings (Tulu)"
        elif bool(re.search(r"(enc|eMch|ench)", s_clean)) and bool(re.search(r"(ull|ullar|ular)", s_clean)):
            kannada_text = "ಎಂಚ ಉಲ್ಲರ್"
            english_trans = "How are you? (Polite)"

        # Common multi-word conversational Tulu phrases table
        CONVERSATIONAL_PHRASES = {
            "mataregla solmelu": ("ಮಾತೆರೆಗ್ಲಾ ಸೊಲ್ಮೆಲು", "Warm heart greetings unto all! (Tulu)"),
            "materegla solmelu": ("ಮಾತೆರೆಗ್ಲಾ ಸೊಲ್ಮೆಲು", "Warm heart greetings unto all! (Tulu)"),
            "maatergla solmelu": ("ಮಾತೆರ್ಗ್ಲಾ ಸೊಲ್ಮೆಲು", "Warm heart greetings unto all! (Tulu)"),
            "solmelu maaterglaa": ("ಸೊಲ್ಮೆಲು ಮಾತೆರ್ಗ್ಲಾ", "Warm heart greetings unto all! (Tulu)"),
            "solmelu materegla": ("ಸೊಲ್ಮೆಲು ಮಾತೆರೆಗ್ಲಾ", "Warm heart greetings unto all! (Tulu)"),
            "encha ullar": ("ಎಂಚ ಉಲ್ಲರ್", "How are you? (Polite)"),
            "eer olpa ullar": ("ಈರ್ ಒಲ್ಪ ಉಲ್ಲರ್", "Where are you situated? (Tulu)"),
            "eerena pudar daane": ("ಈರೆನ ಪುದರ್ ದಾನೆ", "What is your respected name? (Tulu)"),
            "enna pudar": ("ಎನ್ನ ಪುದರ್", "My name is... (Tulu)"),
            "namaskara": ("ನಮಸ್ಕಾರ", "Hello / Respectful greeting"),
            "solmelu": ("ಸೊಲ್ಮೆಲು", "Thank you / Greetings (Tulu)"),
            "untule": ("ಉಂತುಲೆ", "Stand up / Halt (Tulu)"),
            "kullule": ("ಕುಲ್ಲುಲೆ", "Please sit down (Polite)"),
            "barpe": ("ಬರ್ಪೆ", "I am coming (Tulu)"),
            "battmd": ("ಬತ್ತ್ಂಡ್", "It arrived / It came"),
            "tulu paatera": ("ತುಳು ಪಾತೆರ", "Speak in Tulu"),
            "edde dina": ("ಎಡ್ಡೆ ದಿನ", "Good day / Have a good day"),
        }

        if not english_trans and not dict_matches and kannada_text:
            import difflib

            # Step A: Check common conversational multi-word phrases first with length sanity check
            best_p = None
            best_p_score = 0.0
            for p_cand in CONVERSATIONAL_PHRASES.keys():
                len_r = min(len(test_latin), len(p_cand)) / max(len(test_latin), len(p_cand))
                if len_r < 0.60:
                    continue
                sc = difflib.SequenceMatcher(None, test_latin, p_cand).ratio()
                if sc > best_p_score:
                    best_p_score = sc
                    best_p = p_cand

            if best_p and best_p_score >= 0.85:
                kannada_text, english_trans = CONVERSATIONAL_PHRASES[best_p]
            else:
                # Step B: Check against full dataset phrases
                latin_map = {item["latin_phonetic"].lower(): item for item in WORDS_DATASET_1000}
                
                best_lat = None
                best_lat_score = 0.0
                for l_cand in latin_map.keys():
                    len_r = min(len(test_latin), len(l_cand)) / max(len(test_latin), len(l_cand))
                    if len_r < 0.60:
                        continue
                    sc = difflib.SequenceMatcher(None, test_latin, l_cand).ratio()
                    if sc > best_lat_score:
                        best_lat_score = sc
                        best_lat = l_cand

                if best_lat and best_lat_score >= 0.85:
                    matched_item = latin_map[best_lat]
                    kannada_text = matched_item["kannada"]
                    english_trans = matched_item.get("english_meaning", "")
                else:
                    # Step C: Word-by-word snapping if input has multiple words
                    words = kannada_text.split()
                    if len(words) > 1:
                        snapped_words = []
                        meanings = []
                        for w in words:
                            sw, sm = self._snap_single_word(w)
                            snapped_words.append(sw)
                            if sm:
                                meanings.append(sm)
                        kannada_text = " ".join(snapped_words)
                        english_trans = "; ".join(meanings)
                    else:
                        kannada_text, english_trans = self._snap_single_word(kannada_text)

            # Re-check dictionary with snapped word
            if not english_trans:
                dict_matches = lookup_tulu(kannada_text)

        # 5. Multi-Script Generation
        tigalari_text = kannada_to_tigalari(kannada_text)
        latin_text = kannada_to_latin(kannada_text)

        # 6. English Meaning / Translation resolution
        if not english_trans:
            if dict_matches:
                english_trans = dict_matches[0]["english"]
            else:
                if latin_text:
                    dict_matches = lookup_tulu(latin_text)
                    if dict_matches:
                        english_trans = dict_matches[0]["english"]
                if not english_trans:
                    # Leverage Full-Sentence Grammar Translator
                    try:
                        from kannada_tigalari_converter.nlp.sentence_translator import FullSentenceTranslator
                        s_res = FullSentenceTranslator.translate(kannada_text, source_lang="tulu")
                        if s_res and s_res.translated_text:
                            english_trans = s_res.translated_text
                    except Exception as err:
                        record_service_event(
                            "tulu-asr",
                            "post_asr_translation_failed",
                            "Sentence translation fallback failed after ASR decode",
                            level="WARNING",
                            exc=err,
                        )
                if not english_trans:
                    # Fallback to morphology analysis
                    morph = morph_analyze(kannada_text)
                    if morph.english_meaning:
                        english_trans = morph.english_meaning

        if kannada_text != canonical_recognition:
            confidence = min(confidence, 0.5)

        latency = (time.time() - start_time) * 1000.0

        return TuluASRResult(
            kannada=kannada_text,
            tigalari=tigalari_text,
            latin=latin_text,
            english=english_trans,
            confidence=confidence,
            latency_ms=latency,
            device=self.device,
            audio_duration_sec=duration_sec,
            discrete_codes=preset_codes if preset_codes and kannada_text == canonical_recognition else None,
            capability_state=tx_state,
            status_reason=tx_reason,
        )

    @staticmethod
    def _read_adapter_wer(summary_path: str) -> Optional[float]:
        try:
            with open(summary_path, "r", encoding="utf-8") as summary_file:
                return float(json.load(summary_file)["history"]["eval_metrics"]["wer"])
        except (OSError, ValueError, KeyError, TypeError) as err:
            record_service_event(
                "tulu-asr",
                "adapter_summary_unreadable",
                f"Could not read adapter WER from {summary_path}",
                level="WARNING",
                exc=err,
            )
            return None

    @staticmethod
    def _adapter_wer_is_usable(wer: Optional[float]) -> bool:
        return wer is not None and math.isfinite(wer) and 0.0 <= wer < 1.0

    @staticmethod
    def _generation_confidence(generated: Any) -> float:
        """Return mean selected-token probability; this is not a calibrated WER estimate."""
        scores = getattr(generated, "scores", None)
        sequences = getattr(generated, "sequences", None)
        if torch is None or not scores or sequences is None:
            return 0.0
        try:
            token_ids = sequences[:, -len(scores):]
            log_probabilities = []
            for step, logits in enumerate(scores):
                step_log_probs = torch.log_softmax(logits.float(), dim=-1)
                chosen = step_log_probs.gather(1, token_ids[:, step:step + 1])
                log_probabilities.append(chosen.squeeze(1))
            confidence = torch.stack(log_probabilities, dim=1).mean().exp().item()
            return float(min(1.0, max(0.0, confidence)))
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as err:
            record_service_event(
                "tulu-asr",
                "generation_confidence_failed",
                "Unable to compute Whisper token confidence",
                level="WARNING",
                exc=err,
            )
            return 0.0

    def _snap_single_word(self, w: str) -> Tuple[str, str]:
        """Snaps an individual word phonetically against the known Tulu lexicon."""
        if not w:
            return w, ""
        import difflib

        d = lookup_tulu(w)
        exact = next(
            (entry for entry in d if entry.get("tulu_kannada") == w or entry.get("inflected_form") == w),
            None,
        )
        if exact:
            return w, exact["english"]

        w_latin = kannada_to_latin(w).lower().strip()
        latin_map = {item["latin_phonetic"].lower(): item for item in WORDS_DATASET_1000}
        m_lat = difflib.get_close_matches(w_latin, latin_map.keys(), n=1, cutoff=0.85)
        if m_lat:
            item = latin_map[m_lat[0]]
            return item["kannada"], item.get("english_meaning", "")

        kn_map = {item["kannada"]: item for item in WORDS_DATASET_1000}
        m_kn = difflib.get_close_matches(w, kn_map.keys(), n=1, cutoff=0.85)
        if m_kn:
            item = kn_map[m_kn[0]]
            return item["kannada"], item.get("english_meaning", "")

        return w, ""
