"""
Unit tests for AATA Book Library OCR Collector and Tulu-NMT Pipeline.
"""

import os
import sys
import unittest

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from kannada_tigalari_converter.scrapers.aatana_library_collector import (
    get_catalog,
    search_books,
    clean_raw_ocr_text,
    segment_tulu_sentences,
    download_book,
    ocr_image,
    is_url,
)
from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import (
    TuluNMTConfig,
    TuluMonolingualProcessor,
    ParallelCorpusBuilder,
    NMTMetrics,
    load_nmt_benchmark_corpus,
)


class TestAataAndNMT(unittest.TestCase):

    def test_catalog_loaded(self):
        catalog = get_catalog()
        self.assertGreaterEqual(len(catalog), 200)
        first_book = catalog[0]
        self.assertIn("title", first_book)
        self.assertIn("pdf_url", first_book)

    def test_search_books(self):
        matches = search_books("yakshgana")
        self.assertGreaterEqual(len(matches), 1)
        self.assertIn("yakshgana", matches[0]["title"].lower())

    def test_ocr_cleaner(self):
        raw = "AATA Digital Book Library\nPage 12\n\nತುಳುನಾಡಿನಲ್ಲಿ ಪರ್ಬ ಅಥವಾ ಹಬ್ಬ\n\n\n\n\nಅದು ದೀಪಾವಳಿ."
        cleaned = clean_raw_ocr_text(raw)
        self.assertNotIn("AATA Digital Book Library", cleaned)
        self.assertIn("ತುಳುನಾಡಿನಲ್ಲಿ ಪರ್ಬ", cleaned)

    def test_segment_sentences(self):
        text = "ತುಳುನಾಡಿನಲ್ಲಿ ಪರ್ಬ ಅಥವಾ ಹಬ್ಬ ಎಂದರೆ ಅದು ದೀಪಾವಳಿ. ಇದು ಜನಪ್ರಿಯ ಅರಸ ಬಲೀಂದ್ರನನ್ನು ಬರಮಾಡಿಕೊಳ್ಳುವ ಹಬ್ಬ!"
        sentences = segment_tulu_sentences(text)
        self.assertGreaterEqual(len(sentences), 2)
        self.assertTrue(any("ದೀಪಾವಳಿ" in s for s in sentences))

    def test_tulu_monolingual_filter(self):
        # Valid Tulu/Kannada sentence
        valid = "ತುಳು ಕರ್ನಾಟಕ ಬುಕ್ಕ ಕೇರಳೊಡು ಪಾತೆರುನ ಒಂಜಿ ದ್ರಾವಿಡ ಬಾಸೆ."
        self.assertIsNotNone(TuluMonolingualProcessor.clean_sentence(valid))

        # Mostly English noise (should be rejected)
        invalid = "This is a random English sentence with no Kannada 12345."
        self.assertIsNone(TuluMonolingualProcessor.clean_sentence(invalid))

    def test_nmt_metrics(self):
        hyp = "ಈರೆನ ಪುದರ್ ದಾದ?"
        ref = "ಈರೆನ ಪುದರ್ ದಾದ?"
        bleu = NMTMetrics.sentence_bleu(hyp, ref)
        chrf = NMTMetrics.sentence_chrf(hyp, ref)
        self.assertGreater(bleu, 0)
        self.assertEqual(chrf, 100.0)

    def test_parallel_corpus_builder(self):
        builder = ParallelCorpusBuilder()
        builder.add_pair(
            english="What is your name?",
            tulu_kannada="ಈರೆನ ಪುದರ್ ದಾದ?",
            kannada="ನಿಮ್ಮ ಹೆಸರೇನು?"
        )
        self.assertEqual(len(builder.data), 1)
        entry = builder.data[0]
        self.assertEqual(entry["eng_Latn"], "What is your name?")
        self.assertEqual(entry["tcy_Knda"], "ಈರೆನ ಪುದರ್ ದಾದ?")
        # Ensure Tigalari was generated
        self.assertTrue(len(entry["tcy_Tglr"]) > 0)
        self.assertIn("\U00011383", entry["tcy_Tglr"])  # Long II for 'ಈ'

    def test_flores_benchmark_corpus(self):
        corpus = load_nmt_benchmark_corpus()
        self.assertEqual(len(corpus.data), 10)
        # Check that all pairs have Tigalari and phonetic transcriptions
        for pair in corpus.data:
            self.assertTrue(pair["tcy_Tglr"])
            self.assertTrue(pair["tcy_Phonetic"])

    def test_csv_export_integrity(self):
        import csv
        datasets_dir = os.path.join(PARENT_DIR, "datasets")
        subsets_dir = os.path.join(datasets_dir, "subsets")
        csv_1000 = os.path.join(subsets_dir, "tulu_lexicon_1000.csv") if os.path.exists(os.path.join(subsets_dir, "tulu_lexicon_1000.csv")) else os.path.join(datasets_dir, "tulu_lexicon_1000.csv")
        self.assertTrue(os.path.isfile(csv_1000))
        with open(csv_1000, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            self.assertEqual(header[0], "id")
            rows = list(reader)
            self.assertEqual(len(rows), 1000)

        csv_hist = os.path.join(subsets_dir, "tulu_historical_dictionary_1886.csv") if os.path.exists(os.path.join(subsets_dir, "tulu_historical_dictionary_1886.csv")) else os.path.join(datasets_dir, "tulu_historical_dictionary_1886.csv")
        self.assertTrue(os.path.isfile(csv_hist))
        with open(csv_hist, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)
            self.assertEqual(len(rows), 204)

    def test_tulu_wiki_cleaner(self):
        from kannada_tigalari_converter.scrapers.tulu_web_scraper import TuluWikiHarvester
        sample_wiki = "'''ಅಂಗಡಿ ಗೊಬ್ಬು''':ಈ ಗೊಬ್ಬುಡು ಜೋಕುಲು ಅಂಗಡಿಡ್ ಮಲ್ಪುನ ಬ್ಯಾರೊದ ಅನುಕರಣೆನ್ ಮಲ್ಪುನಯರ್ದಾವರ ಈ ಗೊಬ್ಬುಗ್ ಅಂಗಡಿ ಗೊಬ್ಬುಂದು ಪುದರ್ ಬತ್ತ್ಂಡ್. == ಗೊಬ್ಬರೆ ಬೋಡಾಯಿನ ವಸ್ತುಲು =="
        sentences = TuluWikiHarvester.clean_wiki_text(sample_wiki)
        self.assertGreaterEqual(len(sentences), 1)
        self.assertIn("ಅಂಗಡಿ ಗೊಬ್ಬು", sentences[0])
        self.assertNotIn("==", sentences[0])
        self.assertNotIn("'''", sentences[0])


    def test_universal_book_downloader_url_check(self):
        self.assertTrue(is_url("https://archive.org/download/item/book.pdf"))
        self.assertTrue(is_url("http://example.com/doc.pdf"))
        self.assertFalse(is_url("/local/path/to/book.pdf"))
        self.assertFalse(is_url("12"))

    def test_universal_book_downloader_local_file(self):
        local_sample = os.path.join(CURRENT_DIR, "..", "downloads", "Sodara-habba.pdf")
        if os.path.isfile(local_sample):
            resolved = download_book(local_sample)
            self.assertTrue(os.path.isfile(resolved))
            self.assertEqual(os.path.abspath(local_sample), resolved)

    def test_neural_nmt_pair_collection_and_seq2seq(self):
        from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import TuluNMTTrainer
        from kannada_tigalari_converter.nlp.kn_en_translator import CharVocab, MicroSeq2SeqModel
        pairs = TuluNMTTrainer.collect_training_pairs(max_ssot_samples=50)
        self.assertGreaterEqual(len(pairs), 500)
        vocab = CharVocab(extra_tokens=["<tcy2en>", "<en2tcy>"])
        encoded = vocab.encode("solmelu", prefix_token="<tcy2en>")
        self.assertEqual(vocab.decode(encoded), "solmelu")
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        model = MicroSeq2SeqModel(len(vocab), len(vocab), hidden_dim=32)
        pred, conf = model.decode_greedy(torch.tensor([encoded], dtype=torch.long), max_len=10)
        self.assertIsInstance(pred, list)
        self.assertGreaterEqual(conf, 0.0)

    def test_nmt_splits_exclude_flores_benchmark_and_deduplicate_sources(self):
        from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import (
            FLORES_TULU_BENCHMARK_SAMPLES,
            TuluNMTTrainer,
        )

        splits_a = TuluNMTTrainer.create_splits(max_ssot_samples=1500, seed=42)
        splits_b = TuluNMTTrainer.create_splits(max_ssot_samples=1500, seed=42)

        # Deterministic split reproducibility under fixed seed
        self.assertEqual(splits_a["train_records"], splits_b["train_records"])
        self.assertEqual(splits_a["val_records"], splits_b["val_records"])
        self.assertEqual(splits_a["test_records"], splits_b["test_records"])
        self.assertGreater(splits_a["source_duplicates_dropped"], 0)
        self.assertGreater(len(splits_a["train_records"]), 0)
        self.assertGreater(len(splits_a["val_records"]), 0)
        self.assertGreater(len(splits_a["test_records"]), 0)

        # Actively verify FLORES / punctuation-variant rows injected via SSOT are rejected
        import csv
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".csv", encoding="utf-8", delete=False) as tf:
            temp_csv = tf.name
            writer = csv.DictWriter(tf, fieldnames=["tulu_kannada", "english_translation", "corpus_source"])
            writer.writeheader()
            writer.writerow({"tulu_kannada": "ಮಸ್ತ್ ಸೊಲ್ಮೆಲು!", "english_translation": "Many thanks", "corpus_source": "custom"})
            writer.writerow({"tulu_kannada": "ಈರ್ ಓಡೆಗ್ ಪೋಪರ್?", "english_translation": "Where are you going?", "corpus_source": "FLORES NMT Benchmark"})
        try:
            leaked_check = TuluNMTTrainer.create_splits(max_ssot_samples=100, seed=42, ssot_path=temp_csv)
            self.assertEqual(leaked_check["excluded_benchmark_matches"], 2)
        finally:
            if os.path.exists(temp_csv):
                os.remove(temp_csv)

        _, bench_rom, bench_en = TuluNMTTrainer._benchmark_exclusion_sets()
        for split_name in ("train_records", "val_records", "test_records"):
            for rec in splits_a[split_name]:
                self.assertNotIn(rec["norm_tcy"], bench_rom)
                self.assertNotIn(rec["norm_en"], bench_en)

        # Source-level disjointness across train, val, and independent test splits
        split_tcy = {
            k: {r["norm_tcy"] for r in splits_a[k]}
            for k in ("train_records", "val_records", "test_records")
        }
        split_en = {
            k: {r["norm_en"] for r in splits_a[k]}
            for k in ("train_records", "val_records", "test_records")
        }
        self.assertTrue(split_tcy["train_records"].isdisjoint(split_tcy["val_records"]))
        self.assertTrue(split_tcy["train_records"].isdisjoint(split_tcy["test_records"]))
        self.assertTrue(split_tcy["val_records"].isdisjoint(split_tcy["test_records"]))
        self.assertTrue(split_en["train_records"].isdisjoint(split_en["val_records"]))
        self.assertTrue(split_en["train_records"].isdisjoint(split_en["test_records"]))
        self.assertTrue(split_en["val_records"].isdisjoint(split_en["test_records"]))

        # Directional pairs match exact 2x expansion of each independent split
        self.assertEqual(len(splits_a["train_pairs"]), 2 * len(splits_a["train_records"]))
        self.assertEqual(len(splits_a["val_pairs"]), 2 * len(splits_a["val_records"]))
        self.assertEqual(len(splits_a["test_pairs"]), 2 * len(splits_a["test_records"]))
        self.assertEqual(len(FLORES_TULU_BENCHMARK_SAMPLES), 10)

    def test_small_nmt_dataset_partitioning_and_rejection(self):
        from unittest.mock import patch
        from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import TuluNMTTrainer

        def _make_records(n):
            return [
                {"tcy_rom": f"solmelu_{i}", "eng": f"thanks_{i}", "norm_tcy": f"solmelu_{i}", "norm_en": f"thanks_{i}"}
                for i in range(n)
            ]

        # Undersized (< 3 records for 3-way split) must explicitly fail
        for small_n in (0, 1, 2):
            with patch.object(TuluNMTTrainer, "collect_base_records", return_value=(_make_records(small_n), {"excluded_benchmark_matches": 0, "source_duplicates_dropped": 0})):
                with self.assertRaises(ValueError):
                    TuluNMTTrainer.create_splits(val_ratio=0.1, test_ratio=0.1, seed=42)

        # Invalid split ratios rejected
        with self.assertRaises(ValueError):
            TuluNMTTrainer.create_splits(val_ratio=0.6, test_ratio=0.5, seed=42)

        # Small valid datasets (3..9 records) produce non-empty train, val, AND test partitions
        for valid_n in (3, 5, 8):
            with patch.object(TuluNMTTrainer, "collect_base_records", return_value=(_make_records(valid_n), {"excluded_benchmark_matches": 0, "source_duplicates_dropped": 0})):
                sp = TuluNMTTrainer.create_splits(val_ratio=0.1, test_ratio=0.1, seed=42)
                self.assertEqual(sp["total_unique_sources"], valid_n)
                self.assertGreaterEqual(len(sp["train_records"]), 1)
                self.assertGreaterEqual(len(sp["val_records"]), 1)
                self.assertGreaterEqual(len(sp["test_records"]), 1)
                self.assertEqual(
                    len(sp["train_records"]) + len(sp["val_records"]) + len(sp["test_records"]),
                    valid_n,
                )


if __name__ == "__main__":
    unittest.main()
