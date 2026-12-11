#!/usr/bin/env python3
"""
Corpus 2x Expansion & Movie-Dialogue Segregation Integrity Tests
================================================================
Verifies:
1. Master consolidated & SSOT corpora exceed 2x the prior 101,706 baseline (>= 203,412).
2. Segregated cinema/stage-drama dialogues (`tulu_movie_dialogues.csv`) remain
   strictly disjoint from the general master & SSOT corpora.
3. All new Internet-harvested subsets exist, contain valid Unicode 16.0 Tigalari
   and canonical ASCII Romanization, and zero FLORES-200 benchmark leakage.
4. Every dataset CSV stays strictly under GitHub's 100 MiB single-file limit.
"""

import csv
import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import TuluNMTTrainer
from kannada_tigalari_converter.scrapers.data_cleaner import DataCleaner

BASELINE_CORPUS_COUNT = 101_706
TARGET_2X_COUNT = BASELINE_CORPUS_COUNT * 2
GITHUB_HARD_LIMIT_BYTES = 100 * 1024 * 1024  # 104,857,600 bytes


class TestCorpusExpansionAndSeparation(unittest.TestCase):
    """Verifies >= 2x corpus expansion and strict movie/drama dialogue isolation."""

    def test_new_subsets_exist_and_under_github_limit(self):
        required_subsets = (
            "tulu_movie_dialogues.csv",
            "tulu_hf_opus_parallel.csv",
            "tulu_wikisource_books.csv",
            "tulu_wikipedia_expanded.csv",
            "tulu_ia_academy_books.csv",
            "tulu_master_corpus_romanized.csv",
        )
        for fn in required_subsets:
            path = os.path.join(BASE_DIR, "datasets", "subsets", fn)
            self.assertTrue(os.path.isfile(path), f"Missing expanded subset CSV: {path}")
            sz = os.path.getsize(path)
            self.assertGreater(sz, 10_000, f"Subset {fn} unexpectedly tiny ({sz} bytes)")
            self.assertLess(sz, GITHUB_HARD_LIMIT_BYTES, f"Subset {fn} exceeds 100 MiB limit")

    def test_master_corpus_doubled_disjoint_and_de_leaked(self):
        dlg_path = os.path.join(BASE_DIR, "datasets", "subsets", "tulu_movie_dialogues.csv")
        master_path = os.path.join(BASE_DIR, "datasets", "tulu_master_consolidated_corpus.csv")
        ssot_path = os.path.join(BASE_DIR, "datasets", "tulu_master_single_source_of_truth.csv")

        for path in (master_path, ssot_path):
            self.assertTrue(os.path.isfile(path))
            self.assertLess(os.path.getsize(path), GITHUB_HARD_LIMIT_BYTES)

        bench_kn, bench_rom, bench_en = TuluNMTTrainer._benchmark_exclusion_sets()

        dlg_fps = set()
        named_speakers = 0
        with open(dlg_path, "r", encoding="utf-8") as f:
            dlg_rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(dlg_rows), 10_000)

        for r in dlg_rows:
            kn = r["dialogue_kannada"].strip()
            tig = r["dialogue_tigalari"].strip()
            lat = r["dialogue_latin"].strip()
            self.assertTrue(kn and tig and lat)
            self.assertTrue(any(0x11380 <= ord(c) <= 0x113FF for c in tig))
            self.assertTrue(all(ord(c) < 128 for c in lat))
            self.assertNotIn(TuluNMTTrainer._norm_text(kn), bench_kn)
            self.assertNotIn(TuluNMTTrainer._norm_text(lat), bench_rom)
            fp = DataCleaner.compute_fingerprint(kn)
            self.assertTrue(fp)
            dlg_fps.add(fp)
            if r.get("speaker", "Unknown") != "Unknown":
                named_speakers += 1
        self.assertGreaterEqual(named_speakers, 500)

        master_fps = set()
        master_count = 0
        with open(master_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                master_count += 1
                kn = r["tulu_kannada"].strip()
                src = r.get("corpus_source", "")
                self.assertNotIn("flores", src.lower(), f"FLORES benchmark leaked into master: {src}")
                self.assertNotIn(TuluNMTTrainer._norm_text(kn), bench_kn)
                fp = DataCleaner.compute_fingerprint(kn)
                self.assertNotIn(fp, dlg_fps, f"Movie/drama dialogue leaked into master corpus: {kn}")
                self.assertNotIn(fp, master_fps, f"Duplicate canonical fingerprint in master: {kn}")
                master_fps.add(fp)

        self.assertGreaterEqual(
            master_count,
            TARGET_2X_COUNT,
            f"Expected >= 2x baseline ({TARGET_2X_COUNT:,}), got {master_count:,}",
        )

        with open(ssot_path, "r", encoding="utf-8") as f:
            ssot_count = sum(1 for _ in csv.DictReader(f))
        self.assertEqual(ssot_count, master_count)


if __name__ == "__main__":
    unittest.main()
