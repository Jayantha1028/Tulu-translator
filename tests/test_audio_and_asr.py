"""
Unit Tests for Tulu Audio Processing Pipeline and Speech-to-Text (ASR) Engine.
==============================================================================
Tests audio ingestion, resampling, VAD silence trimming, log-Mel spectrograms,
synthetic voice generation, and multi-script transcription on Apple Silicon / CPU.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

# Set project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from kannada_tigalari_converter.asr.tulu_audio_pipeline import (
    AudioPreprocessor,
    SyntheticTuluAudioGenerator
)
from kannada_tigalari_converter.asr.tulu_asr_engine import (
    TuluSpeechRecognizer,
    TuluASRResult
)
from kannada_tigalari_converter.asr import tulu_asr_engine as asr_engine


class TestAudioPreprocessor(unittest.TestCase):
    """Test suite for AudioPreprocessor loading and transformations."""

    def test_load_from_numpy_mono(self):
        # 1-second 440Hz sine wave at 16kHz
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        sine = 0.5 * np.sin(2 * np.pi * 440 * t)

        processed = AudioPreprocessor.load_audio(sine, sr=sr)
        self.assertEqual(len(processed), sr)
        self.assertAlmostEqual(np.max(np.abs(processed)), 0.95, places=2)
        self.assertEqual(processed.dtype, np.float32)

    def test_stereo_to_mono_conversion(self):
        sr = 16000
        stereo = np.zeros((sr, 2), dtype=np.float32)
        stereo[:, 0] = 0.4
        stereo[:, 1] = 0.6

        mono = AudioPreprocessor.load_audio(stereo, sr=sr)
        self.assertEqual(mono.ndim, 1)
        self.assertEqual(len(mono), sr)

    def test_resampling_linear(self):
        # 8kHz audio resampled to 16kHz
        orig_sr = 8000
        t = np.linspace(0, 0.5, orig_sr // 2, endpoint=False)
        audio = 0.6 * np.sin(2 * np.pi * 300 * t)

        resampled = AudioPreprocessor.resample_audio(audio, orig_sr=8000, target_sr=16000)
        self.assertEqual(len(resampled), 8000)  # 0.5s at 16kHz = 8000 samples

    def test_trim_silence(self):
        sr = 16000
        # 0.2s silence + 0.5s tone + 0.2s silence
        silence_prefix = np.zeros(int(0.2 * sr), dtype=np.float32)
        tone_t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)
        tone = 0.8 * np.sin(2 * np.pi * 440 * tone_t).astype(np.float32)
        silence_suffix = np.zeros(int(0.2 * sr), dtype=np.float32)

        padded_audio = np.concatenate([silence_prefix, tone, silence_suffix])
        trimmed = AudioPreprocessor.trim_silence(padded_audio, threshold=0.02)

        # Trimmed length should be less than original padded length
        self.assertLess(len(trimmed), len(padded_audio))
        self.assertGreater(len(trimmed), int(0.4 * sr))

    def test_log_mel_spectrogram_shape(self):
        sr = 16000
        audio = np.random.randn(sr).astype(np.float32) * 0.1
        mel = AudioPreprocessor.compute_log_mel_spectrogram(audio, sr=sr, n_mels=80)

        self.assertEqual(mel.shape[0], 80)
        self.assertGreater(mel.shape[1], 10)


class TestSyntheticAudioGenerator(unittest.TestCase):
    """Test suite for paired synthetic speech generation."""

    def test_synthesize_wav_creation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "test_sample.wav")
            ok = SyntheticTuluAudioGenerator.synthesize_to_wav("ನಮಸ್ಕಾರ", out_wav)
            self.assertTrue(ok)
            self.assertTrue(os.path.exists(out_wav))
            self.assertGreater(os.path.getsize(out_wav), 1000)

            # Load synthesized audio through preprocessor
            audio = AudioPreprocessor.load_audio(out_wav)
            self.assertGreater(len(audio), 4000)
            self.assertEqual(audio.dtype, np.float32)

    def test_training_mode_rejects_tone_only_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "training_sample.wav")
            with patch("kannada_tigalari_converter.asr.tulu_audio_pipeline.subprocess.run", side_effect=FileNotFoundError):
                with self.assertRaisesRegex(RuntimeError, "Refusing to create tone audio"):
                    SyntheticTuluAudioGenerator.synthesize_to_wav(
                        "ನಮಸ್ಕಾರ", out_wav, allow_tone_fallback=False
                    )


class TestTuluSpeechRecognizer(unittest.TestCase):
    """Test suite for Tulu Speech-to-Text ASR Engine."""

    @classmethod
    def setUpClass(cls):
        # These unit tests cover result handling without downloading or loading
        # multi-hundred-megabyte model weights. Neural inference needs a separate
        # integration run with an explicitly available local model.
        cls.engine_init_patch = patch.object(TuluSpeechRecognizer, "_init_engine", return_value=None)
        cls.engine_init_patch.start()
        cls.addClassCleanup(cls.engine_init_patch.stop)
        cls.recognizer = TuluSpeechRecognizer()

    def test_device_selection(self):
        # On modern Apple Silicon, should detect 'mps' or 'cpu'
        self.assertIn(self.recognizer.device, ["mps", "cuda", "cpu"])

    def test_generation_confidence_uses_selected_token_probability(self):
        if asr_engine.torch is None:
            self.skipTest("PyTorch is not installed")
        torch = asr_engine.torch
        generated = type("Generation", (), {
            "sequences": torch.tensor([[0]]),
            "scores": (torch.tensor([[2.0, 0.0]]),),
        })()
        confidence = self.recognizer._generation_confidence(generated)
        self.assertAlmostEqual(confidence, 0.8808, places=3)

    def test_adapter_with_unusable_validation_wer_is_rejected(self):
        self.assertIsNone(TuluSpeechRecognizer._read_adapter_wer("/missing/adapter-summary.json"))
        self.assertFalse(TuluSpeechRecognizer._adapter_wer_is_usable(5.2273))
        self.assertTrue(TuluSpeechRecognizer._adapter_wer_is_usable(0.42))

    def test_uncertain_fuzzy_word_is_not_replaced_by_unrelated_lexicon_entry(self):
        word, _ = self.recognizer._snap_single_word("ಸುಲು")
        self.assertEqual(word, "ಸುಲು")

    def test_transcribe_synthetic_sample(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "namaskara.wav")
            SyntheticTuluAudioGenerator.synthesize_to_wav("ನಮಸ್ಕಾರ", wav_path)

            result = self.recognizer.transcribe(wav_path)
            self.assertIsInstance(result, TuluASRResult)

            # Verify multi-script fields
            self.assertIsInstance(result.kannada, str)
            self.assertIsInstance(result.tigalari, str)
            self.assertIsInstance(result.latin, str)
            self.assertGreaterEqual(result.confidence, 0.0)
            self.assertGreater(result.latency_ms, 0.0)

            # Verify dictionary mapping
            result_dict = result.to_dict()
            self.assertIn("kannada", result_dict)
            self.assertIn("tigalari", result_dict)
            self.assertIn("latin", result_dict)
            self.assertIn("english", result_dict)
            self.assertIn("device", result_dict)

    def test_transcribe_audio_array(self):
        # Test directly with in-memory numpy array
        sr = 16000
        t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 300 * t).astype(np.float32)

        result = self.recognizer.transcribe(audio)
        self.assertIsInstance(result, TuluASRResult)
        self.assertGreaterEqual(result.audio_duration_sec, 0.4)
        self.assertLessEqual(result.confidence, 1.0)
        self.assertEqual(result.kannada, "")
        self.assertEqual(result.confidence, 0.0)

    def test_real_speech_manifest_and_audio_fidelity(self):
        import csv
        manifest_path = os.path.join(BASE_DIR, "datasets", "subsets", "real_speech_manifest.csv")
        if not os.path.isfile(manifest_path):
            manifest_path = os.path.join(BASE_DIR, "datasets", "real_speech_manifest.csv")
        self.assertTrue(os.path.isfile(manifest_path), "real_speech_manifest.csv must exist")

        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertGreaterEqual(len(rows), 1200)
        # Check samples across LanguagesHome, BoLI, Vaani, and Wikimedia Commons Tulu collections
        boli_samples = [r for r in rows if "BoLI" in r["source"]]
        vaani_samples = [r for r in rows if "Vaani" in r["source"]]
        commons_samples = [r for r in rows if "Wikimedia Commons" in r["source"]]
        self.assertGreaterEqual(len(boli_samples), 190)
        self.assertGreaterEqual(len(vaani_samples), 900)
        self.assertGreaterEqual(len(commons_samples), 25)

        for r in rows[:4] + boli_samples[:4] + vaani_samples[:4] + commons_samples[:4]:
            self.assertTrue(bool(r["tulu_kannada"]))
            self.assertTrue(bool(r["tulu_tigalari"]))
            self.assertTrue(bool(r["tulu_latin"]))
            self.assertTrue(all(ord(c) < 128 for c in r["tulu_latin"]))
            self.assertTrue(bool(r["english_translation"]))
            # Verify Tigalari Unicode 16.0 range
            self.assertTrue(any(0x11380 <= ord(c) <= 0x113FF for c in r["tulu_tigalari"]))
            # Verify audio file exists and is readable
            audio_full_path = os.path.join(BASE_DIR, r["audio_path"])
            self.assertTrue(os.path.isfile(audio_full_path), f"Audio file missing: {audio_full_path}")
            audio = AudioPreprocessor.load_audio(audio_full_path)
            self.assertGreater(len(audio), 1000)
            self.assertEqual(audio.dtype, np.float32)

    def test_real_speech_dataset_preparation(self):
        from kannada_tigalari_converter.asr.tulu_asr_trainer import TuluASRTrainer
        trainer = TuluASRTrainer()
        train_ds, val_ds = trainer.prepare_dataset(num_samples=50, val_split=0.2, use_real_speech=True, allow_synthetic_fallback=False)
        self.assertGreaterEqual(len(train_ds) + len(val_ds), 50)
        # Check that samples come from verified native speech collections
        valid_sources = ("LanguagesHome", "BoLI", "Vaani", "Wikimedia Commons")
        for sample in train_ds.samples:
            self.assertTrue(os.path.isfile(sample["audio_path"]))
            self.assertTrue(bool(sample["text_kannada"]))
            self.assertTrue(bool(sample["text_romanized"]))
            self.assertTrue(any(src in sample.get("source", "") for src in valid_sources))

        all_train_ds, all_val_ds = trainer.prepare_dataset(num_samples=0, val_split=0.1, use_real_speech=True, allow_synthetic_fallback=False)
        self.assertGreaterEqual(len(all_train_ds) + len(all_val_ds), 1200)


class TestPhoneticCTCModel(unittest.TestCase):
    """Test suite for the 256-class Discrete Phonetic CTC Acoustic Model."""

    def test_forward_and_greedy_ctc_decode(self):
        if asr_engine.torch is None:
            self.skipTest("PyTorch is not installed")
        torch = asr_engine.torch
        from kannada_tigalari_converter.asr.tulu_phonetic_asr import (
            TuluPhoneticAcousticModel,
            TuluPhoneticASRInference,
        )

        model = TuluPhoneticAcousticModel(num_classes=256)
        dummy_mel = torch.randn(2, 80, 100)
        log_probs = model(dummy_mel)
        self.assertEqual(log_probs.shape, (25, 2, 256))

        decoded = model.decode_greedy(dummy_mel)
        self.assertEqual(len(decoded), 2)
        for seq in decoded:
            self.assertIsInstance(seq, list)
            self.assertTrue(all(0 < c < 256 for c in seq))

        beam_seqs, beam_confs = model.decode_beam_search(dummy_mel, beam_width=4, top_k=6)
        self.assertEqual(len(beam_seqs), 2)
        self.assertEqual(len(beam_confs), 2)
        for conf in beam_confs:
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)

        # Check saved checkpoint inference if present locally
        model_ckpt = os.path.join(BASE_DIR, "models", "tulu_phonetic_ctc", "tulu_phonetic_asr.pt")
        if os.path.isfile(model_ckpt):
            sample_wav = os.path.join(BASE_DIR, "datasets", "subsets", "real_speech_data", "languageshome", "langhome_001.wav")
            if os.path.isfile(sample_wav):
                engine = TuluPhoneticASRInference(model_path=model_ckpt, device="cpu")
                out = engine.transcribe(sample_wav)
                self.assertIn("discrete_codes", out)
                self.assertIn("kannada", out)
                self.assertIn("tigalari", out)
                self.assertIn("romanized", out)
                self.assertIn("confidence", out)

                rec = TuluSpeechRecognizer(device="cpu", asr_backend="phonetic")
                res = rec.transcribe(sample_wav)
                self.assertIsInstance(res, TuluASRResult)
                self.assertGreater(res.latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
