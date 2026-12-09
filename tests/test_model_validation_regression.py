"""
Regression & Statistical Validation Tests
=========================================
Separates deterministic software invariants from empirical ML validation:
1. Verifies bootstrap 95% CI, WER, and CER math.
2. Verifies held-out regression sets have zero overlap with training splits.
3. Runs non-leaky held-out NMT & KN-EN evaluation metrics and checks human-review tracking.
"""

import csv
import os
import tempfile
import unittest

from kannada_tigalari_converter.core.paths import ROOT_DIR
from kannada_tigalari_converter.evaluation import (
    bootstrap_mean_ci,
    bootstrap_ratio_ci,
    build_regression_sets,
    compute_wer_cer_stats,
    run_model_validation,
    sync_human_review_sheet,
)
from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import (
    FLORES_TULU_BENCHMARK_SAMPLES,
    TuluNMTTrainer,
)


class TestModelValidationAndRegression(unittest.TestCase):
    def test_bootstrap_ci_determinism_and_bounds(self):
        vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        a = bootstrap_mean_ci(vals, n_boot=500, seed=42)
        b = bootstrap_mean_ci(vals, n_boot=500, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(a["mean"], 30.0)
        self.assertLessEqual(a["ci_95_low"], a["mean"])
        self.assertLessEqual(a["mean"], a["ci_95_high"])

        ratio = bootstrap_ratio_ci([0, 1, 2], [2, 2, 2], n_boot=500, seed=42)
        self.assertAlmostEqual(ratio["rate"], 0.5, places=4)
        self.assertLessEqual(ratio["ci_95_low"], ratio["rate"])
        self.assertLessEqual(ratio["rate"], ratio["ci_95_high"])

    def test_wer_and_cer_calculations(self):
        refs = ["yaan barpe", "solmelu"]
        hyps = ["yaan barte", "solmelu"]
        stats = compute_wer_cer_stats(refs, hyps, seed=42)
        # 1 word error across 3 ref words = 0.3333
        self.assertAlmostEqual(stats["wer"]["rate"], 1 / 3, places=3)
        # "barpe" vs "barte" = 1 char edit over (10 + 7) = 17 chars
        self.assertAlmostEqual(stats["cer"]["rate"], 1 / 17, places=3)

    def test_regression_sets_isolated_from_training_splits(self):
        paths = build_regression_sets(force=True, seed=42)
        self.assertTrue(os.path.isfile(paths["asr_holdout"]))
        self.assertTrue(os.path.isfile(paths["nmt_holdout"]))
        self.assertTrue(os.path.isfile(paths["kn_en_holdout"]))

        splits = TuluNMTTrainer.create_splits(max_ssot_samples=1500, seed=42)
        train_tcy = {r["norm_tcy"] for r in splits["train_records"]}
        val_tcy = {r["norm_tcy"] for r in splits["val_records"]}
        train_en = {r["norm_en"] for r in splits["train_records"]}
        val_en = {r["norm_en"] for r in splits["val_records"]}

        with open(paths["nmt_holdout"], "r", encoding="utf-8") as f:
            nmt_rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(nmt_rows), 200)
        flores_rows = [r for r in nmt_rows if r["split_name"] == "flores_unseen"]
        self.assertEqual(len(flores_rows), len(FLORES_TULU_BENCHMARK_SAMPLES))

        for r in nmt_rows:
            nt = TuluNMTTrainer._norm_text(r["tcy_romanized"])
            ne = TuluNMTTrainer._norm_text(r["eng_reference"])
            self.assertNotIn(nt, train_tcy)
            self.assertNotIn(nt, val_tcy)
            self.assertNotIn(ne, train_en)
            self.assertNotIn(ne, val_en)

    def test_nmt_and_kn_en_validation_reports_metrics_without_overclaiming(self):
        report = run_model_validation(eval_asr=False, eval_nmt=True, eval_kn_en=True, write_artifacts=False, seed=42)
        self.assertEqual(report["readiness_verdict"], "EXPERIMENTAL_ALPHA")

        nmt_splits = report["nmt"]["splits"]
        for split_name in ("independent_test", "flores_unseen"):
            self.assertIn(split_name, nmt_splits)
            fsm = nmt_splits[split_name]["rule_fsm_baseline"]
            for metric_key in ("tcy2en_bleu", "tcy2en_chrf", "en2tcy_bleu", "en2tcy_chrf"):
                self.assertIn("mean", fsm[metric_key])
                self.assertIn("ci_95_low", fsm[metric_key])
                self.assertIn("ci_95_high", fsm[metric_key])

        kn_en_hyb = report["kn_en"]["hybrid_translator"]
        self.assertIn("ci_95_low", kn_en_hyb["bleu"])
        self.assertIn("ci_95_high", kn_en_hyb["chrf"])
        self.assertEqual(report["human_review"]["reviewed_count"], 0)
        self.assertEqual(report["human_review"]["status"], "PENDING_NATIVE_SPEAKER_REVIEW")

        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch is not installed")
        self.assertIn("neural_nmt_seq2seq", nmt_splits["flores_unseen"])
        self.assertIn("neural_nmt_seq2seq", nmt_splits["independent_test"])
        self.assertTrue(report["kn_en"]["neural_checkpoint_loaded"])
        self.assertIn("neural_seq2seq_only", report["kn_en"])

    def test_human_review_sheet_preserves_manual_annotations(self):
        rows = [
            {
                "model_id": "whisper_tiny_lora",
                "domain": "speech_asr",
                "split_name": "asr_holdout",
                "sample_id": "s1",
                "source_text": "a.wav",
                "reference_text": "yaan barpe",
                "hypothesis_text": "yaan barpe",
                "primary_metric": "WER=0.000",
                "secondary_metric": "CER=0.000",
            },
            {
                "model_id": "tulu_nmt_seq2seq",
                "domain": "translation_tcy2en",
                "split_name": "flores_unseen",
                "sample_id": "f1",
                "source_text": "mast solmelu",
                "reference_text": "Thank you very much.",
                "hypothesis_text": "test",
                "primary_metric": "BLEU=0.00",
                "secondary_metric": "chrF=5.00",
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            sheet = os.path.join(tmpdir, "review.csv")
            s1 = sync_human_review_sheet(rows, sheet_path=sheet)
            self.assertEqual(s1["reviewed_count"], 0)
            self.assertEqual(s1["pending_count"], 2)

            # Simulate native-speaker annotation of one row
            with open(sheet, "r", encoding="utf-8") as f:
                loaded = list(csv.DictReader(f))
            loaded[0]["adequacy_1_to_5"] = "5"
            loaded[0]["fluency_1_to_5"] = "5"
            loaded[0]["script_accuracy_1_to_5"] = "5"
            loaded[0]["reviewer_id"] = "native_tcy_1"
            loaded[0]["review_status"] = "REVIEWED"
            loaded[0]["reviewer_notes"] = "Exact match"
            with open(sheet, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(loaded[0].keys()))
                w.writeheader()
                w.writerows(loaded)

            s2 = sync_human_review_sheet(rows, sheet_path=sheet)
            self.assertEqual(s2["reviewed_count"], 1)
            self.assertEqual(s2["pending_count"], 1)
            self.assertEqual(s2["stale_invalidated_count"], 0)
            self.assertEqual(s2["mean_adequacy_1_to_5"], 5.0)
            self.assertEqual(s2["status"], "PENDING_NATIVE_SPEAKER_REVIEW")

            # Simulate retrained model producing a DIFFERENT hypothesis for rows[0]
            changed_rows = [dict(rows[0]), dict(rows[1])]
            changed_rows[0]["hypothesis_text"] = "yaan illag barpe"
            changed_rows[0]["primary_metric"] = "WER=0.333"
            s3 = sync_human_review_sheet(changed_rows, sheet_path=sheet)
            self.assertEqual(s3["stale_invalidated_count"], 1)
            self.assertEqual(s3["reviewed_count"], 0)
            self.assertEqual(s3["pending_count"], 2)
            self.assertIsNone(s3["mean_adequacy_1_to_5"])
            self.assertEqual(s3["status"], "PENDING_NATIVE_SPEAKER_REVIEW")

            with open(sheet, "r", encoding="utf-8") as f:
                reloaded = list(csv.DictReader(f))
            self.assertEqual(reloaded[0]["hypothesis_text"], "yaan illag barpe")
            self.assertEqual(reloaded[0]["adequacy_1_to_5"], "")
            self.assertEqual(reloaded[0]["reviewer_id"], "")
            self.assertEqual(reloaded[0]["review_status"], "PENDING_HUMAN_REVIEW")
            self.assertIn("Invalidated stale review", reloaded[0]["reviewer_notes"])

    def test_asr_holdout_isolated_across_whisper_and_phonetic_trainers(self):
        from kannada_tigalari_converter.asr.tulu_asr_trainer import TuluASRTrainer
        from kannada_tigalari_converter.asr.tulu_phonetic_asr import TuluPhoneticASRTrainer

        paths = build_regression_sets(force=True, seed=42)
        with open(paths["asr_holdout"], "r", encoding="utf-8") as f:
            holdout_rows = list(csv.DictReader(f))
        holdout_paths = {os.path.normpath(os.path.abspath(os.path.join(ROOT_DIR, r["audio_path"]))) for r in holdout_rows}
        self.assertGreaterEqual(len(holdout_paths), 20)

        whisper_trainer = TuluASRTrainer()
        for num_samples, val_split in ((50, 0.2), (100, 0.1), (289, 0.1)):
            train_ds, val_ds = whisper_trainer.prepare_dataset(
                num_samples=num_samples, val_split=val_split, use_real_speech=True, allow_synthetic_fallback=False
            )
            tr_paths = {os.path.normpath(os.path.abspath(s["audio_path"])) for s in train_ds.samples}
            va_paths = {os.path.normpath(os.path.abspath(s["audio_path"])) for s in val_ds.samples}
            self.assertEqual(tr_paths & holdout_paths, set(), f"Leakage for num_samples={num_samples}")
            self.assertTrue(va_paths.issubset(holdout_paths))

        phon_trainer = TuluPhoneticASRTrainer()
        p_train, p_val = phon_trainer.partition_manifest(val_split=0.1, seed=42)
        p_train_paths = {os.path.normpath(os.path.abspath(s["audio_path"])) for s in p_train}
        p_val_paths = {os.path.normpath(os.path.abspath(s["audio_path"])) for s in p_val}
        self.assertEqual(p_train_paths & holdout_paths, set())
        self.assertTrue(p_val_paths.issubset(holdout_paths))

    def test_tts_signal_sanity_and_native_listening_protocol(self):
        from kannada_tigalari_converter.evaluation import evaluate_tts_regression

        res = evaluate_tts_regression(write_artifacts=False)
        self.assertTrue(res["signal_sanity_only"])
        self.assertIn("native Tulu speaker", res["perceptual_quality_claim"])
        self.assertIn("acoustic_formants", res["backends"])
        fmt = res["backends"]["acoustic_formants"]
        self.assertEqual(fmt["valid_wav_count"], fmt["num_prompts"])
        self.assertGreater(fmt["spectral_centroid_spread_hz"], 200.0)
        self.assertEqual(
            res["human_listening_eval"]["status"], "PENDING_NATIVE_SPEAKER_LISTENING_TEST"
        )

    def test_tts_human_eval_sheet_preserves_speaker_ratings(self):
        from kannada_tigalari_converter.evaluation import sync_tts_human_eval_sheet

        rows = [
            {
                "prompt_id": "tcy_solmelu",
                "language": "tulu",
                "source_mode": "acoustic_formants",
                "phonetic_focus": "sibilant_plus_lateral",
                "input_text": "ಸೊಲ್ಮೆಲು",
                "latin_phonetic": "solmelu",
                "duration_sec": 0.48,
                "rms": 0.176,
                "spectral_centroid_hz": 3349.8,
            },
            {
                "prompt_id": "tcy_undu",
                "language": "tulu",
                "source_mode": "acoustic_formants",
                "phonetic_focus": "epenthetic_half_u",
                "input_text": "ಉಂಡು್",
                "latin_phonetic": "unDu",
                "duration_sec": 0.35,
                "rms": 0.160,
                "spectral_centroid_hz": 1817.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            sheet = os.path.join(tmpdir, "tts_eval.csv")
            s1 = sync_tts_human_eval_sheet(rows, sheet_path=sheet)
            self.assertEqual(s1["reviewed_count"], 0)
            self.assertEqual(s1["pending_count"], 2)
            self.assertEqual(s1["status"], "PENDING_NATIVE_SPEAKER_LISTENING_TEST")

            with open(sheet, "r", encoding="utf-8") as f:
                loaded = list(csv.DictReader(f))
            loaded[0]["mos_naturalness_1_to_5"] = "3"
            loaded[0]["intelligibility_1_to_5"] = "4"
            loaded[0]["tulu_phoneme_accuracy_1_to_5"] = "4"
            loaded[0]["native_speaker_dialect"] = "Common/Udupi Tulu"
            loaded[0]["reviewer_id"] = "native_tcy_listener_1"
            with open(sheet, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(loaded[0].keys()))
                w.writeheader()
                w.writerows(loaded)

            s2 = sync_tts_human_eval_sheet(rows, sheet_path=sheet)
            self.assertEqual(s2["reviewed_count"], 1)
            self.assertEqual(s2["pending_count"], 1)
            self.assertEqual(s2["stale_invalidated_count"], 0)
            self.assertEqual(s2["mean_mos_naturalness_1_to_5"], 3.0)
            self.assertEqual(s2["mean_tulu_phoneme_accuracy_1_to_5"], 4.0)
            self.assertEqual(s2["status"], "PENDING_NATIVE_SPEAKER_LISTENING_TEST")

            # Changing TTS synthesized acoustics invalidates stale MOS ratings
            changed_tts = [dict(rows[0]), dict(rows[1])]
            changed_tts[0]["spectral_centroid_hz"] = 2810.5
            s3 = sync_tts_human_eval_sheet(changed_tts, sheet_path=sheet)
            self.assertEqual(s3["stale_invalidated_count"], 1)
            self.assertEqual(s3["reviewed_count"], 0)
            self.assertEqual(s3["pending_count"], 2)
            self.assertIsNone(s3["mean_mos_naturalness_1_to_5"])
            self.assertEqual(s3["status"], "PENDING_NATIVE_SPEAKER_LISTENING_TEST")

    def test_measured_roundtrip_coverage_reports_unmapped_codepoints(self):
        from kannada_tigalari_converter.benchmark import TuluBenchmarkSuite

        cov = TuluBenchmarkSuite.measure_roundtrip_coverage()
        blk = cov["kannada_block"]
        self.assertGreater(blk["assigned_codepoints"], 85)
        self.assertLess(blk["roundtrip_exact"], blk["assigned_codepoints"])
        self.assertGreater(len(blk["unmapped_codepoints"]), 0)
        self.assertIn("internal_1000", cov["corpora"])
        self.assertEqual(cov["corpora"]["internal_1000"]["kn_tigalari_exact"], 1000)


if __name__ == "__main__":
    unittest.main()
