"""
kannada_tigalari_converter.asr.tulu_tts_engine
==============================================
Text-to-Speech (TTS) audio synthesis engine for Tulu, Kannada, and English.
Combines system voices with a phoneme-by-phoneme articulatory cascade formant
synthesizer driven directly by `TuluPhoneticCodec` discrete phonetic IDs.
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import sys
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core import detect_script, tigalari_to_kannada
from ..core.observability import (
    CAPABILITY_ERROR,
    CAPABILITY_FALLBACK_USED,
    CAPABILITY_READY,
    record_service_event,
)
from ..core.tulu_phonetic_codec import TuluPhoneticCodec, TuluSymbol
from ..lexicon.romanization_scheme import to_canonical_roman

# Vowel formant targets (F1, F2, F3 in Hz, relative duration weight)
_VOWEL_FORMANTS: Dict[int, Tuple[float, float, float, float]] = {
    TuluSymbol.VOWEL_A: (730.0, 1090.0, 2440.0, 0.085),
    TuluSymbol.VOWEL_AA: (750.0, 1120.0, 2450.0, 0.145),
    TuluSymbol.MATRA_AA: (750.0, 1120.0, 2450.0, 0.145),
    TuluSymbol.VOWEL_I: (290.0, 2250.0, 2980.0, 0.085),
    TuluSymbol.MATRA_I: (290.0, 2250.0, 2980.0, 0.085),
    TuluSymbol.VOWEL_II: (270.0, 2320.0, 3050.0, 0.145),
    TuluSymbol.MATRA_II: (270.0, 2320.0, 3050.0, 0.145),
    TuluSymbol.VOWEL_U: (320.0, 870.0, 2240.0, 0.085),
    TuluSymbol.MATRA_U: (320.0, 870.0, 2240.0, 0.085),
    TuluSymbol.VOWEL_UU: (290.0, 810.0, 2200.0, 0.145),
    TuluSymbol.MATRA_UU: (290.0, 810.0, 2200.0, 0.145),
    TuluSymbol.VOWEL_E: (500.0, 1850.0, 2550.0, 0.090),
    TuluSymbol.MATRA_E: (500.0, 1850.0, 2550.0, 0.090),
    TuluSymbol.VOWEL_EE: (440.0, 1980.0, 2600.0, 0.150),
    TuluSymbol.MATRA_EE: (440.0, 1980.0, 2600.0, 0.150),
    TuluSymbol.VOWEL_TULU_AE: (660.0, 1720.0, 2430.0, 0.110),
    TuluSymbol.MATRA_TULU_AE: (660.0, 1720.0, 2430.0, 0.110),
    TuluSymbol.VOWEL_TULU_AAE: (690.0, 1760.0, 2450.0, 0.155),
    TuluSymbol.MATRA_TULU_AAE: (690.0, 1760.0, 2450.0, 0.155),
    TuluSymbol.VOWEL_O: (470.0, 880.0, 2320.0, 0.090),
    TuluSymbol.MATRA_O: (470.0, 880.0, 2320.0, 0.090),
    TuluSymbol.VOWEL_OO: (420.0, 820.0, 2290.0, 0.150),
    TuluSymbol.MATRA_OO: (420.0, 820.0, 2290.0, 0.150),
    TuluSymbol.VOWEL_AI: (640.0, 1650.0, 2550.0, 0.145),
    TuluSymbol.MATRA_AI: (640.0, 1650.0, 2550.0, 0.145),
    TuluSymbol.VOWEL_AU: (620.0, 980.0, 2380.0, 0.145),
    TuluSymbol.MATRA_AU: (620.0, 980.0, 2380.0, 0.145),
    TuluSymbol.TULU_HALF_U: (390.0, 1320.0, 2350.0, 0.065),
}

_FRICATIVE_IDS = frozenset({
    TuluSymbol.CONS_SH_PALATAL, TuluSymbol.CONS_SH_RETRO,
    TuluSymbol.CONS_S, TuluSymbol.CONS_H, TuluSymbol.VISARGA,
})
_NASAL_IDS = frozenset({
    TuluSymbol.CONS_NG, TuluSymbol.CONS_NY, TuluSymbol.CONS_N_RETRO,
    TuluSymbol.CONS_N, TuluSymbol.CONS_M, TuluSymbol.ANUSVARA, TuluSymbol.CANDRABINDU,
})
_ASPIRATED_STOPS = frozenset({
    TuluSymbol.CONS_KH, TuluSymbol.CONS_GH, TuluSymbol.CONS_CHH, TuluSymbol.CONS_JH,
    TuluSymbol.CONS_TH_RETRO, TuluSymbol.CONS_DH_RETRO, TuluSymbol.CONS_TH,
    TuluSymbol.CONS_DH, TuluSymbol.CONS_PH, TuluSymbol.CONS_BH,
})


class TuluTTSEngine:
    """TTS Synthesizer supporting Tulu, Kannada, and English articulatory formant & system speech."""

    SAMPLE_RATE: int = 16000

    LANGUAGE_PROFILES: Dict[str, Dict[str, Any]] = {
        "tulu": {
            "base_f0": 135.0,
            "f1": 680.0,
            "f2": 1750.0,
            "f3": 2600.0,
            "cadence_factor": 1.0,
            "description": "Tulu phonology (distinctive 'ae', half-u vowels and retroflex cadence)"
        },
        "kannada": {
            "base_f0": 145.0,
            "f1": 550.0,
            "f2": 1550.0,
            "f3": 2650.0,
            "cadence_factor": 0.96,
            "description": "Standard Kannada phonology (syllable-timed vowel clarity)"
        },
        "english": {
            "base_f0": 125.0,
            "f1": 500.0,
            "f2": 1700.0,
            "f3": 2500.0,
            "cadence_factor": 0.92,
            "description": "English phonology (stress-timed rhythm with terminal pitch drop)"
        }
    }

    @classmethod
    def synthesize_speech(
        cls,
        text: str,
        script: str = "auto",
        language: str = "auto",
        speed_rate: float = 1.0,
        prefer_formant: bool = False,
    ) -> Dict[str, Any]:
        """Synthesize spoken audio into WAV format for Tulu, Kannada, or English."""
        text = text.strip()
        if not text:
            record_service_event(
                "tulu-tts",
                "empty_tts_input",
                "Empty text rejected for TTS synthesis",
                level="WARNING",
                capability_state=CAPABILITY_ERROR,
            )
            return {
                "success": False,
                "capability_state": CAPABILITY_ERROR,
                "error": "Empty text provided for synthesis",
                "audio_base64": "",
            }

        detected = detect_script(text) if script == "auto" else script
        if detected == "tigalari":
            kannada_text = tigalari_to_kannada(text)
            latin_text = to_canonical_roman(kannada_text)
        elif detected == "kannada":
            kannada_text = text
            latin_text = to_canonical_roman(text)
        else:
            latin_text = text
            from ..core import latin_to_kannada
            kannada_text = latin_to_kannada(text)

        if language == "auto":
            lower_words = text.lower().split()
            if any(w in ("what", "where", "how", "the", "thank", "you", "is", "your", "good", "morning") for w in lower_words):
                lang_profile = "english"
            elif detected == "kannada":
                lang_profile = "kannada"
            else:
                lang_profile = "tulu"
        else:
            lang_profile = language.lower() if language.lower() in cls.LANGUAGE_PROFILES else "tulu"

        audio_bytes = None
        source_mode = "acoustic_formants"
        capability_state = CAPABILITY_READY
        status_reason = ""
        if not prefer_formant:
            audio_bytes = cls._try_macos_say(kannada_text, latin_text, lang_profile, speed_rate)
            if audio_bytes:
                source_mode = "system_tts"
                status_reason = "Synthesized via macOS native system speech"

        if not audio_bytes:
            synth_input = kannada_text or latin_text or text
            audio_bytes = cls._synthesize_formant_wav(synth_input, lang_profile=lang_profile, speed_rate=speed_rate)
            source_mode = "acoustic_formants"
            if not prefer_formant:
                capability_state = CAPABILITY_FALLBACK_USED
                status_reason = "System TTS unavailable or failed; used articulatory formant fallback"
                record_service_event(
                    "tulu-tts",
                    "tts_formant_fallback",
                    status_reason,
                    level="INFO",
                    capability_state=CAPABILITY_FALLBACK_USED,
                )
            else:
                status_reason = "Synthesized via requested articulatory formant engine"

        b64 = base64.b64encode(audio_bytes).decode("ascii")
        return {
            "success": True,
            "capability_state": capability_state,
            "status_reason": status_reason,
            "text": text,
            "script": detected,
            "language_profile": lang_profile,
            "kannada": kannada_text,
            "latin_phonetic": latin_text,
            "romanized": latin_text,
            "format": "wav",
            "source_mode": source_mode,
            "audio_base64": b64,
            "audio_uri": f"data:audio/wav;base64,{b64}",
        }

    @classmethod
    def _try_macos_say(
        cls, kannada_text: str, latin_text: str, language: str, speed_rate: float
    ) -> Optional[bytes]:
        if sys.platform != "darwin":
            return None

        try:
            voices_list = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=2).stdout.lower()
        except Exception as err:
            record_service_event("tulu-tts", "macos_voice_probe_failed", "Failed listing macOS TTS voices", level="WARNING", exc=err)
            voices_list = ""

        voice_candidate = None
        if language == "english":
            for v in ("samantha", "daniel", "karen", "alex", "fred"):
                if v in voices_list:
                    voice_candidate = v
                    break
            speak_text = latin_text
        elif language == "kannada":
            for v in ("veena", "sangeeta", "rishi", "kavya"):
                if v in voices_list:
                    voice_candidate = v
                    break
            speak_text = kannada_text if voice_candidate in ("veena", "sangeeta") else latin_text
        else:
            for v in ("veena", "sangeeta", "rishi", "kavya", "samantha"):
                if v in voices_list:
                    voice_candidate = v
                    break
            speak_text = kannada_text if voice_candidate in ("veena", "sangeeta") else latin_text

        rate_wpm = str(int(160 * max(0.5, min(2.5, speed_rate))))
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf_aiff:
            aiff_path = tf_aiff.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_wav:
            wav_path = tf_wav.name

        try:
            cmd = ["say", "-o", aiff_path, "-r", rate_wpm]
            if voice_candidate:
                cmd.extend(["-v", voice_candidate])
            cmd.append(speak_text)
            res = subprocess.run(cmd, capture_output=True, timeout=3)
            if res.returncode == 0 and os.path.exists(aiff_path) and os.path.getsize(aiff_path) > 100:
                conv_res = subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff_path, wav_path],
                    capture_output=True,
                    timeout=3,
                )
                if conv_res.returncode == 0 and os.path.exists(wav_path):
                    with open(wav_path, "rb") as f:
                        return f.read()
        except Exception as err:
            record_service_event(
                "tulu-tts",
                "macos_say_failed",
                "macOS system speech synthesis failed; falling back to formant engine",
                level="WARNING",
                capability_state=CAPABILITY_FALLBACK_USED,
                exc=err,
            )
        finally:
            for p in (aiff_path, wav_path):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError as rm_err:
                        record_service_event("tulu-tts", "temp_audio_cleanup_failed", f"Failed deleting {p}", level="WARNING", exc=rm_err)
        return None

    @classmethod
    def _synthesize_formant_wav(cls, text: str, lang_profile: str = "tulu", speed_rate: float = 1.0) -> bytes:
        """
        Articulatory phoneme-by-phoneme acoustic waveform synthesizer driven by
        TuluPhoneticCodec symbol IDs (stop bursts, aspiration, nasal murmur, fricative
        noise, and coarticulated multi-formant vowels).
        """
        profile = cls.LANGUAGE_PROFILES.get(lang_profile, cls.LANGUAGE_PROFILES["tulu"])
        sr = cls.SAMPLE_RATE
        rate = max(0.5, min(2.0, speed_rate)) * profile["cadence_factor"]
        base_f0 = profile["base_f0"]

        codes = TuluPhoneticCodec.encode(text) or [TuluSymbol.VOWEL_A]
        segments: List[np.ndarray] = []
        rng = np.random.default_rng(42)

        n_codes = len(codes)
        for i, code in enumerate(codes):
            prog = i / max(1, n_codes)
            f0 = base_f0 * (1.06 - 0.14 * prog)

            if code in (TuluSymbol.SPACE, TuluSymbol.NEWLINE, TuluSymbol.PUNCT_COMMA):
                segments.append(np.zeros(int(sr * 0.08 / rate), dtype=np.float32))
                continue
            if code in (TuluSymbol.PUNCT_PERIOD, TuluSymbol.DANDA, TuluSymbol.DOUBLE_DANDA):
                segments.append(np.zeros(int(sr * 0.14 / rate), dtype=np.float32))
                continue
            if code in (TuluSymbol.VIRAMA, TuluSymbol.CONJOINER, TuluSymbol.GEMINATION_MARK):
                continue

            if code in _VOWEL_FORMANTS:
                f1, f2, f3, dur = _VOWEL_FORMANTS[code]
                segments.append(cls._render_voiced_segment(sr, dur / rate, f0, f1, f2, f3))
            elif 50 <= code <= 85:
                next_code = codes[i + 1] if i + 1 < n_codes else TuluSymbol.PAD
                has_explicit_vowel = next_code in _VOWEL_FORMANTS or next_code in (
                    TuluSymbol.VIRAMA, TuluSymbol.CONJOINER, TuluSymbol.GEMINATION_MARK
                )
                if code in _FRICATIVE_IDS:
                    segments.append(cls._render_fricative_segment(sr, 0.065 / rate, code, rng))
                elif code in _NASAL_IDS:
                    segments.append(cls._render_voiced_segment(sr, 0.065 / rate, f0 * 0.97, 280.0, 950.0, 2200.0, amp=0.55))
                else:
                    # Consonant stop closure + burst (plus aspiration if aspirated)
                    dur_c = 0.055 / rate if code in _ASPIRATED_STOPS else 0.042 / rate
                    segments.append(cls._render_consonant_burst(sr, dur_c, f0, code in _ASPIRATED_STOPS, rng))

                # Inherent 'a' vowel if consonant is un-marked by virama/matra
                if not has_explicit_vowel:
                    f1, f2, f3, dur_a = _VOWEL_FORMANTS[TuluSymbol.VOWEL_A]
                    segments.append(cls._render_voiced_segment(sr, dur_a / rate, f0, f1, f2, f3))
            elif code in _NASAL_IDS:
                segments.append(cls._render_voiced_segment(sr, 0.055 / rate, f0 * 0.96, 280.0, 1000.0, 2250.0, amp=0.5))
            else:
                segments.append(cls._render_voiced_segment(
                    sr, 0.075 / rate, f0, profile["f1"], profile["f2"], profile["f3"], amp=0.5
                ))

        waveform = np.concatenate(segments) if segments else np.zeros(int(sr * 0.5), dtype=np.float32)
        if len(waveform) < int(sr * 0.35):
            pad_tail = np.zeros(int(sr * 0.35) - len(waveform), dtype=np.float32)
            waveform = np.concatenate([waveform, pad_tail])

        final_wave = np.clip(waveform * 0.78, -1.0, 1.0)
        int16_data = (final_wave * 32767.0).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(int16_data.tobytes())
        return buf.getvalue()

    @staticmethod
    def _render_voiced_segment(
        sr: int, duration: float, f0: float, f1: float, f2: float, f3: float, amp: float = 0.75
    ) -> np.ndarray:
        n = max(16, int(sr * duration))
        t = np.linspace(0, duration, n, endpoint=False)
        sig = (
            0.52 * np.sin(2 * np.pi * f0 * t)
            + 0.27 * np.sin(2 * np.pi * f1 * t)
            + 0.14 * np.sin(2 * np.pi * f2 * t)
            + 0.07 * np.sin(2 * np.pi * f3 * t)
        )
        env = np.hanning(n) * 0.35 + 0.65
        env[: min(40, n // 4)] = np.linspace(0.0, float(env[min(40, n // 4)]), min(40, n // 4))
        env[-min(40, n // 4) :] = np.linspace(float(env[-min(40, n // 4)]), 0.0, min(40, n // 4))
        return (sig * env * amp).astype(np.float32)

    @staticmethod
    def _render_consonant_burst(
        sr: int, duration: float, f0: float, aspirated: bool, rng: np.random.Generator
    ) -> np.ndarray:
        n = max(16, int(sr * duration))
        silence = n // 2
        burst_n = n - silence
        t = np.linspace(0, burst_n / sr, burst_n, endpoint=False)
        noise = rng.normal(0.0, 0.25 if aspirated else 0.14, size=burst_n)
        voicing = 0.22 * np.sin(2 * np.pi * f0 * t)
        burst = (noise + voicing) * np.exp(-t * 45.0)
        return np.concatenate([np.zeros(silence, dtype=np.float32), burst.astype(np.float32)])

    @staticmethod
    def _render_fricative_segment(
        sr: int, duration: float, symbol_id: int, rng: np.random.Generator
    ) -> np.ndarray:
        n = max(16, int(sr * duration))
        noise = rng.normal(0.0, 0.25, size=n).astype(np.float32)
        if symbol_id == TuluSymbol.CONS_S:
            # High-frequency emphasis via simple first-difference high-pass
            noise[1:] = noise[1:] - 0.85 * noise[:-1]
        elif symbol_id in (TuluSymbol.CONS_SH_PALATAL, TuluSymbol.CONS_SH_RETRO):
            noise[1:] = noise[1:] - 0.45 * noise[:-1]
        return (noise * np.hanning(n)).astype(np.float32)
