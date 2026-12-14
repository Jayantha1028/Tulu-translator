"""
Tulu Audio Preprocessing & Acoustic Feature Extraction Pipeline
===============================================================
Handles audio ingestion, normalization, Voice Activity Detection (VAD),
80-channel log-Mel spectrogram generation, and paired synthetic speech generation.

Standards:
- Sample Rate: 16,000 Hz (16kHz)
- Channels: Mono (1 channel)
- Bit Depth: 32-bit float normalized to [-1.0, 1.0]
- Features: 80-channel Log-Mel Spectrogram matching Whisper / IndicASR standards
"""

import os
import sys
import wave
import io
import math
import subprocess
import numpy as np
from typing import Tuple, List, Optional, Union, Dict, BinaryIO

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from ..core.observability import (
        CAPABILITY_ERROR,
        CAPABILITY_FALLBACK_USED,
        record_service_event,
    )
except ImportError:
    from kannada_tigalari_converter.core.observability import (
        CAPABILITY_ERROR,
        CAPABILITY_FALLBACK_USED,
        record_service_event,
    )

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import torch
    import torchaudio
    import torchaudio.transforms as T
except ImportError:
    torch = None
    torchaudio = None
    T = None


class AudioPreprocessor:
    """
    Standardized audio loader, normalizer, and acoustic feature extractor.
    """

    TARGET_SR: int = 16000

    @classmethod
    def load_audio(cls, source: Union[str, bytes, BinaryIO, np.ndarray], sr: Optional[int] = None) -> np.ndarray:
        """
        Loads audio from a file path, raw bytes, file-like buffer, or numpy array.
        Converts to 16,000 Hz mono float32 in [-1.0, 1.0].
        """
        if isinstance(source, np.ndarray):
            audio = source.astype(np.float32)
            current_sr = sr or cls.TARGET_SR
        elif isinstance(source, (bytes, bytearray)):
            buffer = io.BytesIO(source)
            if sf:
                audio, current_sr = sf.read(buffer, dtype="float32")
            else:
                audio, current_sr = cls._load_wav_buffer(buffer)
        elif isinstance(source, io.IOBase):
            if sf:
                audio, current_sr = sf.read(source, dtype="float32")
            else:
                audio, current_sr = cls._load_wav_buffer(source)
        elif isinstance(source, str):
            if not os.path.exists(source):
                raise FileNotFoundError(f"Audio file not found: {source}")
            if sf:
                audio, current_sr = sf.read(source, dtype="float32")
            elif source.lower().endswith(".wav"):
                with wave.open(source, "rb") as wf:
                    audio, current_sr = cls._load_wave_obj(wf)
            else:
                raise RuntimeError(f"Cannot load non-wav file without soundfile: {source}")
        else:
            raise TypeError(f"Unsupported audio source type: {type(source)}")

        # Convert stereo / multichannel to mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)

        # Resample to 16,000 Hz if necessary
        if current_sr != cls.TARGET_SR:
            audio = cls.resample_audio(audio, current_sr, cls.TARGET_SR)

        # Peak amplitude normalization
        max_val = np.max(np.abs(audio))
        if max_val > 1e-5:
            audio = audio / max_val * 0.95

        return audio.astype(np.float32)

    @staticmethod
    def _load_wave_obj(wf: wave.Wave_read) -> Tuple[np.ndarray, int]:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

        if sampwidth == 2:
            data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            data = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=-1)
        return data, sr

    @classmethod
    def _load_wav_buffer(cls, buffer: BinaryIO) -> Tuple[np.ndarray, int]:
        with wave.open(buffer, "rb") as wf:
            return cls._load_wave_obj(wf)

    @classmethod
    def resample_audio(cls, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Resamples audio from orig_sr to target_sr using scipy or linear interpolation."""
        if orig_sr == target_sr or len(audio) == 0:
            return audio

        num_target_samples = int(round(len(audio) * float(target_sr) / orig_sr))
        try:
            from scipy import signal
            resampled = signal.resample(audio, num_target_samples)
            return resampled.astype(np.float32)
        except ImportError:
            # Linear interpolation fallback
            orig_indices = np.linspace(0, len(audio) - 1, len(audio))
            target_indices = np.linspace(0, len(audio) - 1, num_target_samples)
            resampled = np.interp(target_indices, orig_indices, audio)
            return resampled.astype(np.float32)

    @classmethod
    def trim_silence(cls, audio: np.ndarray, frame_duration_ms: int = 30, threshold: float = 0.02) -> np.ndarray:
        """
        Trims leading and trailing silence based on short-term root-mean-square (RMS) energy.
        """
        if len(audio) == 0:
            return audio

        frame_len = int(cls.TARGET_SR * (frame_duration_ms / 1000.0))
        num_frames = len(audio) // frame_len
        if num_frames == 0:
            return audio

        energies = []
        for i in range(num_frames):
            frame = audio[i * frame_len:(i + 1) * frame_len]
            rms = np.sqrt(np.mean(frame ** 2))
            energies.append(rms)

        # Adaptive threshold based on audio peak to avoid clipping soft speech
        max_energy = max(energies) if energies else 0.0
        effective_threshold = max(0.005, min(threshold, max_energy * 0.10))

        # Find first and last frames above threshold
        start_frame = 0
        for i, e in enumerate(energies):
            if e > effective_threshold:
                start_frame = max(0, i - 1)
                break

        end_frame = num_frames
        for i in range(num_frames - 1, -1, -1):
            if energies[i] > effective_threshold:
                end_frame = min(num_frames, i + 2)
                break

        start_sample = start_frame * frame_len
        end_sample = min(len(audio), end_frame * frame_len)
        trimmed = audio[start_sample:end_sample]
        return trimmed if len(trimmed) > 0 else audio

    @classmethod
    def compute_log_mel_spectrogram(
        cls,
        audio: np.ndarray,
        sr: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
    ) -> np.ndarray:
        """
        Computes 80-channel log-Mel spectrogram aligned with Whisper/ASR standards.
        Shape: (n_mels, time_steps)
        """
        if torch is not None and torchaudio is not None:
            tensor = torch.from_numpy(audio).float()
            mel_transform = T.MelSpectrogram(
                sample_rate=sr,
                n_fft=n_fft,
                win_length=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                power=2.0,
            )
            mel_spec = mel_transform(tensor)
            log_mel = torch.log(torch.clamp(mel_spec, min=1e-5))
            return log_mel.numpy()

        # Pure NumPy / SciPy fallback
        try:
            from scipy import signal
            freqs, times, Sxx = signal.spectrogram(
                audio, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length, mode='magnitude'
            )
            # Simple triangular mel filterbank approximation
            n_freqs = Sxx.shape[0]
            mel_filters = np.zeros((n_mels, n_freqs))
            for i in range(n_mels):
                center = int((i + 1) * n_freqs / (n_mels + 2))
                left = int(i * n_freqs / (n_mels + 2))
                right = int((i + 2) * n_freqs / (n_mels + 2))
                for j in range(left, center):
                    mel_filters[i, j] = (j - left) / max(1, center - left)
                for j in range(center, right):
                    mel_filters[i, j] = (right - j) / max(1, right - center)

            mel_spec = np.dot(mel_filters, Sxx)
            log_mel = np.log(np.maximum(mel_spec, 1e-5))
            return log_mel
        except Exception as err:
            record_service_event(
                "tulu-audio",
                "mel_spectrogram_fallback",
                "SciPy/torchaudio log-Mel extraction failed; returning zero spectrogram",
                level="ERROR",
                capability_state=CAPABILITY_ERROR,
                exc=err,
            )
            return np.zeros((n_mels, max(1, len(audio) // hop_length)), dtype=np.float32)


class SyntheticTuluAudioGenerator:
    """
    Generates paired speech samples using native macOS Indian voice synthesis.
    A tone-only fallback is available for tests and previews, but is not valid ASR data.
    """

    @classmethod
    def synthesize_to_wav(
        cls,
        text_kannada: str,
        output_wav_path: str,
        rate: Optional[int] = None,
        allow_tone_fallback: bool = True,
    ) -> bool:
        """
        Synthesizes a sentence in Kannada script into a 16kHz WAV file.
        Uses native macOS 'say -v Soumya' (Kannada voice) if available. The
        tone-only fallback is for tests/previews and can be disabled by trainers.
        :param rate: Speaking rate in WPM (e.g. 150=slow, 175=normal, 205=fast).
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_wav_path)), exist_ok=True)
        temp_aiff = output_wav_path.replace(".wav", ".aiff")

        # 1. Attempt macOS native Kannada voice
        try:
            cmd = ["say", "-v", "Soumya"]
            if rate:
                cmd.extend(["-r", str(rate)])
            cmd.extend([text_kannada, "-o", temp_aiff])
            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=12,
            )
            if res.returncode == 0 and os.path.exists(temp_aiff):
                # Load, normalize to 16kHz mono, and write WAV
                audio = AudioPreprocessor.load_audio(temp_aiff)
                if sf:
                    sf.write(output_wav_path, audio, AudioPreprocessor.TARGET_SR)
                else:
                    cls._write_simple_wav(output_wav_path, audio, AudioPreprocessor.TARGET_SR)
                if os.path.exists(temp_aiff):
                    os.remove(temp_aiff)
                return True
        except Exception as err:
            record_service_event(
                "tulu-audio",
                "system_tts_unavailable",
                "macOS 'say' synthesis failed; evaluating tone fallback flag",
                level="WARNING",
                capability_state=CAPABILITY_FALLBACK_USED,
                exc=err,
            )

        if not allow_tone_fallback:
            raise RuntimeError(
                "No speech synthesis backend is available. Refusing to create tone audio for ASR training."
            )

        # 2. Fallback acoustic tone synthesis (for automated testing in CI/CD without macOS voices)
        audio = cls._synthesize_acoustic_tones(text_kannada)
        if sf:
            sf.write(output_wav_path, audio, AudioPreprocessor.TARGET_SR)
        else:
            cls._write_simple_wav(output_wav_path, audio, AudioPreprocessor.TARGET_SR)
        return True

    @staticmethod
    def _write_simple_wav(filepath: str, audio: np.ndarray, sr: int = 16000):
        int_data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(filepath, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(int_data.tobytes())

    @staticmethod
    def _synthesize_acoustic_tones(text: str, sr: int = 16000) -> np.ndarray:
        """Deterministic acoustic phonetic waveform generator for testing environments."""
        duration = max(0.5, len(text) * 0.08)
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        # Generate base pitch (F0 ~ 140 Hz) + harmonic formants
        f0 = 140.0
        wave_data = (
            0.5 * np.sin(2 * np.pi * f0 * t) +
            0.3 * np.sin(2 * np.pi * (f0 * 2.2) * t) +
            0.15 * np.sin(2 * np.pi * (f0 * 3.5) * t)
        )
        # Apply envelope
        envelope = np.ones_like(t)
        attack = int(sr * 0.05)
        decay = int(sr * 0.05)
        if len(t) > attack + decay:
            envelope[:attack] = np.linspace(0, 1, attack)
            envelope[-decay:] = np.linspace(1, 0, decay)
        return (wave_data * envelope * 0.8).astype(np.float32)


def generate_baseline_paired_dataset(output_dir: str, num_samples: int = 25) -> str:
    """
    Generates an initial ground-truth paired audio dataset (Audio WAV <-> Multi-Script Text)
    from core Tulu vocabulary words.
    """
    from ..lexicon.words_dataset_250 import WORDS_DATASET_250
    import csv

    os.makedirs(output_dir, exist_ok=True)
    manifest_csv = os.path.join(output_dir, "paired_audio_manifest.csv")

    records = []
    for item in WORDS_DATASET_250[:num_samples]:
        item_id = item["id"]
        kn_text = item["kannada"]
        wav_filename = f"tulu_sample_{item_id:03d}.wav"
        wav_path = os.path.join(output_dir, wav_filename)

        SyntheticTuluAudioGenerator.synthesize_to_wav(kn_text, wav_path, allow_tone_fallback=False)

        records.append({
            "id": item_id,
            "audio_file": wav_filename,
            "tulu_kannada": kn_text,
            "tulu_tigalari": item["expected_tigalari"],
            "tulu_latin": item["latin_phonetic"],
            "english": item["english_meaning"],
        })

    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "audio_file", "tulu_kannada", "tulu_tigalari", "tulu_latin", "english"])
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    print(f"✓ Generated {len(records)} paired audio benchmark samples in {output_dir}")
    return manifest_csv


def resolve_real_speech_manifest_path(manifest_path: Optional[str] = None) -> str:
    """Resolve `real_speech_manifest.csv` consistently across training and evaluation."""
    from ..core.paths import ROOT_DIR, resolve_dataset_path

    if manifest_path and os.path.isfile(manifest_path):
        return manifest_path
    resolved = resolve_dataset_path("real_speech_manifest.csv", prefer_subsets=True)
    if os.path.isfile(resolved):
        return resolved
    fallback = os.path.join(ROOT_DIR, "datasets", "subsets", "real_speech_manifest.csv")
    if os.path.isfile(fallback):
        return fallback
    root_fallback = os.path.join(ROOT_DIR, "datasets", "real_speech_manifest.csv")
    if os.path.isfile(root_fallback):
        return root_fallback
    raise FileNotFoundError("Could not locate real_speech_manifest.csv")


def partition_real_speech_manifest(
    manifest_path: Optional[str] = None,
    val_split: float = 0.1,
    seed: int = 42,
    min_duration_sec: float = 0.3,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Create one canonical, deterministic train/holdout split over all eligible
    recordings in `real_speech_manifest.csv` (seed=42, val_split=0.1 by default).
    Both ASR trainers (Whisper LoRA, Phonetic CTC) and regression evaluation must
    use this shared partition so held-out clips never leak into training sets.
    A manifest row is eligible only when its on-disk audio is usable and its
    Kannada/Tigalari pair is present and consistent. Manifest duration alone is
    not trusted because some harvested files are truncated or silent.
    """
    import csv
    import random
    from ..core.paths import ROOT_DIR
    from ..lexicon.romanization_scheme import to_canonical_roman
    from ..core.kannada_tigalari import kannada_to_tigalari

    try:
        import soundfile as sf
        import numpy as np
    except ImportError:
        sf = None
        np = None

    allowed_tig_punctuation = set(" .,!?;:()'-\"\u0964\u0965\u200c\u200d")

    def has_valid_tigalari_pair(kannada: str, tigalari: str) -> bool:
        if not kannada or not tigalari:
            return False
        if any(not (0x11380 <= ord(ch) <= 0x113FF or ch.isspace() or ch in allowed_tig_punctuation)
               for ch in tigalari):
            return False
        return tigalari == kannada_to_tigalari(kannada)

    def has_usable_audio(path: str) -> Tuple[bool, float]:
        # Apply the same signal gate with either decoder so missing optional
        # soundfile support cannot silently weaken training eligibility.
        try:
            if sf is not None:
                audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
                mono = audio.mean(axis=1)
            else:
                import wave
                with wave.open(path, "rb") as wav:
                    sample_rate = wav.getframerate()
                    channels = wav.getnchannels()
                    sample_width = wav.getsampwidth()
                    frames = wav.getnframes()
                    raw = wav.readframes(frames)
                dtype_by_width = {1: np.uint8, 2: np.int16, 4: np.int32}
                dtype = dtype_by_width.get(sample_width)
                if dtype is None:
                    return False, 0.0
                mono_frames = np.frombuffer(raw, dtype=dtype).astype(np.float32)
                if sample_width == 1:
                    mono_frames = (mono_frames - 128.0) / 128.0
                else:
                    mono_frames /= float(2 ** (8 * sample_width - 1))
                if channels > 1:
                    mono_frames = mono_frames.reshape(-1, channels).mean(axis=1)
                mono = mono_frames

            duration = len(mono) / float(sample_rate) if sample_rate else 0.0
            if not duration or duration < min_duration_sec or not np.isfinite(mono).all():
                return False, duration
            rms = float(np.sqrt(np.mean(mono * mono))) if len(mono) else 0.0
            silence_ratio = float(np.mean(np.abs(mono) < 0.005)) if len(mono) else 1.0
            clipping_ratio = float(np.mean(np.abs(mono) >= 0.999)) if len(mono) else 1.0
            return rms >= 0.003 and silence_ratio <= 0.80 and clipping_ratio <= 0.01, duration
        except (OSError, RuntimeError, ValueError, ZeroDivisionError):
            return False, 0.0

    target_manifest = resolve_real_speech_manifest_path(manifest_path)
    eligible: List[Dict[str, str]] = []
    seen_audio: set = set()
    seen_texts: set = set()

    with open(target_manifest, "r", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            raw_audio = (row.get("audio_path") or "").strip()
            if not raw_audio:
                continue
            full_audio = raw_audio if os.path.isabs(raw_audio) else os.path.join(ROOT_DIR, raw_audio)
            norm_audio = os.path.normpath(full_audio)
            if not os.path.isfile(full_audio):
                continue

            audio_ok, actual_duration = has_usable_audio(full_audio)
            if not audio_ok:
                continue

            kn = (row.get("tulu_kannada") or "").strip()
            rom = (row.get("tulu_latin") or "").strip()
            tig = (row.get("tulu_tigalari") or "").strip()
            if not kn or len(kn) > 240 or not has_valid_tigalari_pair(kn, tig):
                continue
            if not rom and kn:
                rom = to_canonical_roman(kn)
            if not rom:
                continue
            norm_txt = " ".join((kn or rom).split()).lower()
            if norm_audio in seen_audio or (norm_txt and norm_txt in seen_texts):
                continue
            seen_audio.add(norm_audio)
            if norm_txt:
                seen_texts.add(norm_txt)

            audio_id = (row.get("audio_id") or f"real_{idx}").strip()
            eligible.append({
                "id": audio_id,
                "audio_id": audio_id,
                "raw_audio_path": raw_audio,
                "audio_path": full_audio,
                "duration_sec": str(round(actual_duration, 3)),
                "tulu_kannada": kn,
                "text_kannada": kn,
                "tulu_tigalari": tig,
                "text_tigalari": tig,
                "tulu_latin": rom,
                "text_romanized": rom,
                "english_translation": (row.get("english_translation") or "").strip(),
                "source": (row.get("source") or "real_speech_manifest").strip(),
            })

    if not eligible:
        return [], []

    rng = random.Random(seed)
    shuffled = list(eligible)
    rng.shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, []

    split_idx = max(1, min(len(shuffled) - 1, int(len(shuffled) * (1.0 - val_split))))
    return shuffled[:split_idx], shuffled[split_idx:]
