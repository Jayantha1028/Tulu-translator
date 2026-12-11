#!/usr/bin/env python3
"""
Publish Tulu Datasets & Speech Audioset to Hugging Face Hub
=========================================================
Packages and pushes:
  1. `JayanthaNayak/tulu-master-corpus`: All non-dialogue text, lexical, book,
     Wikipedia/Wikisource, parallel, and held-out NMT/OCR regression datasets,
     plus the isolated `subsets/tulu_movie_dialogues.csv` dataset.
  2. `JayanthaNayak/tulu-speech-audioset`: Standardized 16kHz mono PCM16 Tulu speech
     recordings packaged cleanly as HuggingFace Audio Parquet `train` and `test`
     splits alongside `real_speech_manifest.csv` and `asr_holdout_regression.csv`.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from kannada_tigalari_converter.asr.tulu_audio_pipeline import partition_real_speech_manifest
from kannada_tigalari_converter.core.paths import DATASETS_DIR, DOWNLOADS_DIR, SUBSETS_DIR

STAGING_ROOT = os.path.join(DOWNLOADS_DIR, "hf_staging")
HF_CORPUS_REPO = "JayanthaNayak/tulu-master-corpus"
HF_AUDIO_REPO = "JayanthaNayak/tulu-speech-audioset"


CORPUS_README = """---
language:
- tcy
- kn
- en
license: mit
task_categories:
- translation
- text-generation
- fill-mask
pretty_name: Tulu-Tigalari Master Corpus & Movie Dialogues
size_categories:
- 100K<n<1M
configs:
- config_name: default
  data_files:
  - split: train
    path: tulu_master_single_source_of_truth.csv
- config_name: consolidated
  data_files:
  - split: train
    path: tulu_master_consolidated_corpus.csv
- config_name: romanized
  data_files:
  - split: train
    path: subsets/tulu_master_corpus_romanized.csv
- config_name: movie_dialogues
  data_files:
  - split: train
    path: subsets/tulu_movie_dialogues.csv
- config_name: wikisource_books
  data_files:
  - split: train
    path: subsets/tulu_wikisource_books.csv
- config_name: wikipedia_expanded
  data_files:
  - split: train
    path: subsets/tulu_wikipedia_expanded.csv
- config_name: ia_academy_books
  data_files:
  - split: train
    path: subsets/tulu_ia_academy_books.csv
- config_name: hf_opus_parallel
  data_files:
  - split: train
    path: subsets/tulu_hf_opus_parallel.csv
- config_name: historical_gold_25k
  data_files:
  - split: train
    path: subsets/tulu_historical_gold_25k.csv
- config_name: lexicon_1000
  data_files:
  - split: train
    path: subsets/tulu_lexicon_1000.csv
- config_name: nmt_holdout_regression
  data_files:
  - split: test
    path: subsets/regression/nmt_holdout_regression.csv
- config_name: kn_en_holdout_regression
  data_files:
  - split: test
    path: subsets/regression/kn_en_holdout_regression.csv
---

# Tulu-Tigalari Master Corpus & Segregated Movie Dialogues

Multi-script corpus for **Tulu** (`tcy`), aligned across Kannada script (`U+0C80–U+0CFF`), Unicode 16.0 Tulu-Tigalari script (`U+11380–U+113FF`), and canonical ASCII Romanization alongside English translations.

## Highlights
- **Master Non-Dialogue Corpus (`tulu_master_single_source_of_truth.csv` / `tulu_master_consolidated_corpus.csv`)**: **209,155** deduplicated entries combining Tulu Wikisource proofread books (`46,886`), Internet Archive Karnataka Tulu Sahitya Academy books (`24,178`), Tulu Wikipedia (`22,122`), HuggingFace & OPUS parallel pairs (`10,614`), Historical Gold 25k (`23,139`), Brigel/Manner historical lexicons, syntactic paradigms, and AATA OCR.
- **Segregated Movie & Stage-Play Dialogues (`subsets/tulu_movie_dialogues.csv`)**: **12,974** cinema and stage-drama (`nataka`) dialogue entries (240 named speakers), kept strictly disjoint from the main corpus (`0` canonical fingerprint overlap).
- **Benchmark Hygiene**: FLORES-200 benchmark sentences (`FLORES NMT Benchmark`) are strictly excluded from all training corpora.

## Quick Usage
```python
from datasets import load_dataset

corpus = load_dataset("JayanthaNayak/tulu-master-corpus", "default")
dialogues = load_dataset("JayanthaNayak/tulu-master-corpus", "movie_dialogues")
```

- GitHub Repository: https://github.com/Jayantha1028/Tulu-translator
"""


AUDIO_README_TEMPLATE = """---
language:
- tcy
- kn
- en
license: cc-by-4.0
task_categories:
- automatic-speech-recognition
pretty_name: Tulu Real Spoken Audio Dataset (16kHz)
size_categories:
- 1K<n<10K
dataset_info:
  features:
  - name: audio
    dtype:
      audio:
        sampling_rate: 16000
  - name: audio_id
    dtype: string
  - name: duration_sec
    dtype: float32
  - name: tulu_kannada
    dtype: string
  - name: tulu_tigalari
    dtype: string
  - name: tulu_latin
    dtype: string
  - name: english_translation
    dtype: string
  - name: source
    dtype: string
  splits:
  - name: train
    num_examples: {n_train}
  - name: test
    num_examples: {n_test}
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
  - split: test
    path: data/test-*.parquet
---

# Tulu Real Spoken Audio Dataset (`{n_total:,}` Clips / `{hours:.2f} Hours`)

Standardized `16,000 Hz` mono PCM16 spoken Tulu ASR dataset paired across Kannada script, Unicode 16.0 Tigalari script (`U+11380–U+113FF`), and canonical ASCII Romanization.

## Composition
| Source | Clips | License / Attribution |
| :--- | :---: | :--- |
| **Vaani Tulu (Dakshin Kannada)** | {n_vaani:,} | CC-BY-4.0 (`grushaaaaa/indic-dialect-asr`, filtered intelligible) |
| **BoLI Tulu Showcase (LIFE / Bhasha)** | {n_boli:,} | Research / Community Showcase |
| **LanguagesHome Native Collection** | {n_langhome:,} | Native Speaker Collection |
| **Wikimedia Commons (Spell4Wiki & Lingua Libre)** | {n_commons:,} | CC-BY / CC-BY-SA |
| **Total** | **{n_total:,}** | **{hours:.2f} Hours (`{total_sec:,.1f}s`)** |

## Canonical Splits
- `train`: **{n_train:,}** eligible (`>= 0.3s`) recordings (`{n_total:,}` total manifest rows)
- `test`: **{n_test:,}** held-out regression recordings (zero speaker-utterance overlap with `train`, matching `regression/asr_holdout_regression.csv`)

## Quick Usage
```python
from datasets import load_dataset

ds = load_dataset("JayanthaNayak/tulu-speech-audioset")
```

- GitHub Repository: https://github.com/Jayantha1028/Tulu-translator
"""


def stage_corpus_repo() -> str:
    """Stages all curated text/CSV/regression datasets without raw scratch files."""
    stage_dir = os.path.join(STAGING_ROOT, "tulu-master-corpus")
    if os.path.exists(stage_dir):
        shutil.rmtree(stage_dir)
    os.makedirs(os.path.join(stage_dir, "subsets"), exist_ok=True)

    for fn in ("tulu_master_consolidated_corpus.csv", "tulu_master_single_source_of_truth.csv"):
        src = os.path.join(DATASETS_DIR, fn)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(stage_dir, fn))

    for root, dirs, files in os.walk(SUBSETS_DIR):
        rel = os.path.relpath(root, SUBSETS_DIR)
        # Keep raw WAVs strictly in tulu-speech-audioset; copy manifests, CSVs, JSONs, OCR scan images
        if rel == "real_speech_data" or rel.startswith("real_speech_data" + os.sep):
            continue
        dst_root = os.path.join(stage_dir, "subsets") if rel == "." else os.path.join(stage_dir, "subsets", rel)
        os.makedirs(dst_root, exist_ok=True)
        for f in files:
            if f.startswith(".") or f == "manner_1886_raw.txt":
                continue
            if f.endswith((".csv", ".json", ".jsonl", ".png")):
                shutil.copy2(os.path.join(root, f), os.path.join(dst_root, f))

    with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(CORPUS_README)
    return stage_dir


def _build_audio_parquet(records: List[Dict[str, str]], out_parquet: str) -> None:
    """Writes HuggingFace-native Audio(sampling_rate=16000) Parquet shard via PyArrow."""
    audio_objs: List[Dict[str, Any]] = []
    audio_ids: List[str] = []
    durations: List[float] = []
    kannadas: List[str] = []
    tigalaris: List[str] = []
    latins: List[str] = []
    english_vals: List[str] = []
    sources: List[str] = []

    for r in records:
        audio_abs = r["audio_path"]
        with open(audio_abs, "rb") as af:
            wav_bytes = af.read()
        audio_objs.append({"bytes": wav_bytes, "path": os.path.basename(audio_abs)})
        audio_ids.append(str(r.get("audio_id", "")))
        durations.append(float(r.get("duration_sec") or 0.0))
        kannadas.append(str(r.get("tulu_kannada", "")))
        tigalaris.append(str(r.get("tulu_tigalari", "")))
        latins.append(str(r.get("tulu_latin", "")))
        english_vals.append(str(r.get("english_translation", "")))
        sources.append(str(r.get("source", "")))

    schema = pa.schema([
        pa.field("audio", pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
        pa.field("audio_id", pa.string()),
        pa.field("duration_sec", pa.float32()),
        pa.field("tulu_kannada", pa.string()),
        pa.field("tulu_tigalari", pa.string()),
        pa.field("tulu_latin", pa.string()),
        pa.field("english_translation", pa.string()),
        pa.field("source", pa.string()),
    ])
    hf_meta = {
        "info": {
            "features": {
                "audio": {"sampling_rate": 16000, "_type": "Audio"},
                "audio_id": {"dtype": "string", "_type": "Value"},
                "duration_sec": {"dtype": "float32", "_type": "Value"},
                "tulu_kannada": {"dtype": "string", "_type": "Value"},
                "tulu_tigalari": {"dtype": "string", "_type": "Value"},
                "tulu_latin": {"dtype": "string", "_type": "Value"},
                "english_translation": {"dtype": "string", "_type": "Value"},
                "source": {"dtype": "string", "_type": "Value"},
            }
        }
    }
    schema = schema.with_metadata({b"huggingface": json.dumps(hf_meta).encode("utf-8")})
    table = pa.Table.from_pydict(
        {
            "audio": audio_objs,
            "audio_id": audio_ids,
            "duration_sec": durations,
            "tulu_kannada": kannadas,
            "tulu_tigalari": tigalaris,
            "tulu_latin": latins,
            "english_translation": english_vals,
            "source": sources,
        },
        schema=schema,
    )
    os.makedirs(os.path.dirname(out_parquet), exist_ok=True)
    pq.write_table(table, out_parquet)


def stage_audio_repo() -> str:
    """Stages Audio Parquet train/test splits and manifests cleanly."""
    stage_dir = os.path.join(STAGING_ROOT, "tulu-speech-audioset")
    if os.path.exists(stage_dir):
        shutil.rmtree(stage_dir)
    os.makedirs(os.path.join(stage_dir, "data"), exist_ok=True)
    os.makedirs(os.path.join(stage_dir, "regression"), exist_ok=True)

    train_recs, test_recs = partition_real_speech_manifest(val_split=0.1, seed=42, min_duration_sec=0.3)
    print(f"[HF Audio Stage] train={len(train_recs)}, test={len(test_recs)}")

    _build_audio_parquet(train_recs, os.path.join(stage_dir, "data", "train-00000-of-00001.parquet"))
    _build_audio_parquet(test_recs, os.path.join(stage_dir, "data", "test-00000-of-00001.parquet"))

    manifest_path = os.path.join(SUBSETS_DIR, "real_speech_manifest.csv")
    shutil.copy2(manifest_path, os.path.join(stage_dir, "real_speech_manifest.csv"))
    shutil.copy2(
        os.path.join(SUBSETS_DIR, "regression", "asr_holdout_regression.csv"),
        os.path.join(stage_dir, "regression", "asr_holdout_regression.csv"),
    )

    n_vaani = n_boli = n_langhome = n_commons = n_total = 0
    total_sec = 0.0
    with open(manifest_path, "r", encoding="utf-8") as mf:
        for row in csv.DictReader(mf):
            n_total += 1
            total_sec += float(row.get("duration_sec") or 0.0)
            src = (row.get("source") or "")
            if "Vaani" in src:
                n_vaani += 1
            elif "BoLI" in src:
                n_boli += 1
            elif "LanguagesHome" in src:
                n_langhome += 1
            elif "Wikimedia Commons" in src:
                n_commons += 1

    readme_text = AUDIO_README_TEMPLATE.format(
        n_train=len(train_recs),
        n_test=len(test_recs),
        n_total=n_total,
        total_sec=total_sec,
        hours=total_sec / 3600.0,
        n_vaani=n_vaani,
        n_boli=n_boli,
        n_langhome=n_langhome,
        n_commons=n_commons,
    )
    with open(os.path.join(stage_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_text)
    return stage_dir, n_total


def main() -> None:
    api = HfApi()
    whoami = api.whoami()
    print(f"[*] Authenticated to Hugging Face as: {whoami.get('name')}")

    corpus_dir = stage_corpus_repo()
    audio_dir, n_audio_total = stage_audio_repo()

    print(f"\n[*] Ensuring dataset repo exists: {HF_CORPUS_REPO}")
    api.create_repo(repo_id=HF_CORPUS_REPO, repo_type="dataset", private=False, exist_ok=True)
    print(f"[*] Uploading text/dialogue/lexicon corpus folder -> {HF_CORPUS_REPO}...")
    api.upload_folder(
        folder_path=corpus_dir,
        repo_id=HF_CORPUS_REPO,
        repo_type="dataset",
        commit_message="Sync Tulu master corpus, subsets, and regression manifests",
    )

    print(f"\n[*] Ensuring dataset repo exists: {HF_AUDIO_REPO}")
    api.create_repo(repo_id=HF_AUDIO_REPO, repo_type="dataset", private=False, exist_ok=True)
    print(f"[*] Uploading {n_audio_total:,}-clip 16kHz Tulu speech audioset -> {HF_AUDIO_REPO}...")
    api.upload_folder(
        folder_path=audio_dir,
        repo_id=HF_AUDIO_REPO,
        repo_type="dataset",
        commit_message=f"Upload {n_audio_total:,} standardized 16kHz Tulu speech recordings (train/test Parquet + manifests)",
    )

    print("\n" + "=" * 72)
    print("HUGGING FACE UPLOAD COMPLETE")
    print("=" * 72)
    print(f"  Corpus URL   : https://huggingface.co/datasets/{HF_CORPUS_REPO}")
    print(f"  Audioset URL : https://huggingface.co/datasets/{HF_AUDIO_REPO}")
    print("=" * 72)


if __name__ == "__main__":
    main()
