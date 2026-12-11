#!/usr/bin/env python3
"""
Expanded Authentic Tulu Speech Audio Harvester & 16kHz Standardizer
===================================================================
Collects, validates, resamples, and registers authentic spoken Tulu audio into
`datasets/subsets/real_speech_data/` and `datasets/subsets/real_speech_manifest.csv`
for Whisper-LoRA and Discrete Phonetic CTC ASR training.

Sources integrated on top of the existing LanguagesHome (91) + BoLI (198) clips:
  1. `grushaaaaa/indic-dialect-asr` (`Vaani/Karnataka_DakshinKannada` CC-BY-4.0,
     native Dakshina Kannada Tulu speech, 16kHz mono PCM16 WAVs + clean transcripts)
  2. Wikimedia Commons `Category:Files_uploaded_by_spell4wiki_in_tcy` and
     `Category:Lingua_Libre_pronunciation-tcy` (native Tulu word recordings converted
     to standardized 16kHz mono PCM16 WAVs).
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from kannada_tigalari_converter.core.kannada_tigalari import kannada_to_tigalari
from kannada_tigalari_converter.core.paths import DOWNLOADS_DIR, SUBSETS_DIR
from kannada_tigalari_converter.core.tulu_phonetic_codec import encode_to_custom_code
from kannada_tigalari_converter.lexicon.romanization_scheme import to_canonical_roman
from kannada_tigalari_converter.lexicon.tulu_dictionary import TULU_DICTIONARY
from kannada_tigalari_converter.scrapers.data_cleaner import DataCleaner

AUDIO_DL_DIR = os.path.join(DOWNLOADS_DIR, "audio_expansion")
PARQUET_URL = "https://huggingface.co/datasets/grushaaaaa/indic-dialect-asr/resolve/main/tulu/train-00000-of-00001.parquet"
PARQUET_PATH = os.path.join(AUDIO_DL_DIR, "indic_dialect_asr_tulu.parquet")

VAANI_AUDIO_DIR = os.path.join(SUBSETS_DIR, "real_speech_data", "vaani_tulu")
COMMONS_AUDIO_DIR = os.path.join(SUBSETS_DIR, "real_speech_data", "commons_tcy")
MANIFEST_PATH = os.path.join(SUBSETS_DIR, "real_speech_manifest.csv")

TARGET_SR = 16000
HEADERS = {
    "User-Agent": "TuluTranslatorCorpusBot/1.0 (https://github.com/Jayantha1028/Tulu-translator)"
}
SSL_CTX = ssl._create_unverified_context()


def clean_vaani_transcript(raw_sentence: str) -> Optional[str]:
    """Cleans Vaani Kannada-script Tulu transcript annotations cleanly."""
    if not raw_sentence:
        return None
    low = raw_sentence.lower()
    if "unintelligible" in low or "inaudible" in low or "<unk>" in low:
        return None
    s = re.sub(r"</?[^>]+>\]?", " ", raw_sentence)
    s = re.sub(r"[\{\[][^{}\[\]]*[\}\]]", " ", s)
    s = DataCleaner.normalize_unicode(s)
    s = s.replace("---", " ").replace("—", " ").replace("–", " ")
    s = re.sub(r"\s+([.,?!])", r"\1", s)
    s = " ".join(s.split()).strip()
    if sum(1 for ch in s if "\u0C80" <= ch <= "\u0CFF") < 2:
        return None
    if re.search(r"[A-Za-z0-9]", s):
        return None
    return s


def standardize_to_pcm16_wav(audio: np.ndarray, sr: int, out_wav: str) -> float:
    """Converts audio array to 16kHz mono PCM16 WAV and returns duration in seconds."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    if sr != TARGET_SR and len(audio) > 0:
        num_samples = max(1, int(round(len(audio) * TARGET_SR / sr)))
        audio = signal.resample(audio, num_samples).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
    if peak > 0.99:
        audio = (audio / peak) * 0.95
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    sf.write(out_wav, audio, TARGET_SR, subtype="PCM_16")
    return round(len(audio) / TARGET_SR, 3)


def ensure_vaani_parquet() -> str:
    """Downloads `grushaaaaa/indic-dialect-asr` Tulu parquet if not cached locally."""
    os.makedirs(AUDIO_DL_DIR, exist_ok=True)
    if os.path.isfile(PARQUET_PATH) and os.path.getsize(PARQUET_PATH) > 10_000_000:
        return PARQUET_PATH
    print(f"[Vaani Audio] Downloading {PARQUET_URL} -> {PARQUET_PATH}...")
    req = urllib.request.Request(PARQUET_URL, headers=HEADERS)
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=240) as resp, open(PARQUET_PATH, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return PARQUET_PATH


def harvest_vaani_tulu(seen_texts: Set[str]) -> List[Dict[str, str]]:
    """Extracts clean 16kHz WAVs and paired multi-script rows from Vaani Tulu parquet."""
    pq_path = ensure_vaani_parquet()
    df = pq.ParquetFile(pq_path).read().to_pandas()
    os.makedirs(VAANI_AUDIO_DIR, exist_ok=True)

    rows: List[Dict[str, str]] = []
    skipped = 0
    for idx, rec in enumerate(df.itertuples(index=False), start=1):
        kn = clean_vaani_transcript(getattr(rec, "sentence", ""))
        if not kn:
            skipped += 1
            continue
        norm = " ".join(kn.split()).lower()
        if norm in seen_texts:
            skipped += 1
            continue

        audio_obj = getattr(rec, "audio", None)
        audio_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
        if not audio_bytes:
            skipped += 1
            continue
        try:
            samples, sr = sf.read(io.BytesIO(audio_bytes))
        except Exception:
            skipped += 1
            continue

        audio_id = f"vaani_dk_{idx:04d}"
        out_abs = os.path.join(VAANI_AUDIO_DIR, f"{audio_id}.wav")
        if os.path.isfile(out_abs) and os.path.getsize(out_abs) > 1000:
            try:
                info = sf.info(out_abs)
                dur = round(float(info.duration), 3)
            except Exception:
                dur = standardize_to_pcm16_wav(samples, sr, out_abs)
        else:
            dur = standardize_to_pcm16_wav(samples, sr, out_abs)
        if dur < 0.30 or not encode_to_custom_code(kn):
            if os.path.exists(out_abs):
                os.remove(out_abs)
            skipped += 1
            continue

        tig = kannada_to_tigalari(kn)
        rom = to_canonical_roman(kn)
        if not tig or not rom or not all(ord(c) < 128 for c in rom):
            if os.path.exists(out_abs):
                os.remove(out_abs)
            skipped += 1
            continue

        seen_texts.add(norm)
        rel_path = os.path.relpath(out_abs, ROOT_DIR)
        rows.append({
            "audio_id": audio_id,
            "audio_path": rel_path,
            "duration_sec": f"{dur:.2f}",
            "tulu_kannada": kn,
            "tulu_tigalari": tig,
            "tulu_latin": rom,
            "english_translation": "Vaani Dakshina Kannada Tulu Speech",
            "source": "Vaani Tulu (Dakshin Kannada)",
        })

    print(f"[Vaani Audio] Harvested {len(rows):,} valid 16kHz WAV clips (skipped {skipped}).")
    return rows


def _commons_json(url: str) -> Dict[str, Any]:
    time.sleep(0.45)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_commons_word_and_speaker(file_title: str) -> Tuple[Optional[str], str]:
    """Extracts spoken Tulu Kannada lemma and speaker from Wikimedia Commons filename."""
    base = file_title.replace("File:", "", 1)
    stem, _ = os.path.splitext(base)

    # Format 1: LL-Q34251 (tcy)-Speaker-Word.wav or LL-Q67999865 (tcy)-Speaker-Word.wav
    m_ll = re.match(r"^LL-Q\d+\s*\(tcy\)\s*-\s*([^-]+?)\s*-\s*(.+)$", stem, flags=re.IGNORECASE)
    if m_ll:
        speaker, word = m_ll.group(1).strip(), m_ll.group(2).strip()
        if any("\u0C80" <= c <= "\u0CFF" for c in word):
            return DataCleaner.normalize_unicode(word), f"Lingua Libre ({speaker})"

    # Format 2: Tcy-Word.ogg (spell4wiki)
    m_tcy = re.match(r"^Tcy\s*-\s*(.+)$", stem, flags=re.IGNORECASE)
    if m_tcy:
        word = m_tcy.group(1).strip()
        if any("\u0C80" <= c <= "\u0CFF" for c in word):
            return DataCleaner.normalize_unicode(word), "Spell4Wiki Tulu"

    return None, ""


def harvest_wikimedia_commons_tulu(
    seen_texts: Set[str],
    start_index: int = 1,
) -> List[Dict[str, str]]:
    """Downloads native spoken Tulu lexicon clips from Wikimedia Commons."""
    categories = (
        "Category:Lingua_Libre_pronunciation-tcy",
        "Category:Files_uploaded_by_spell4wiki_in_tcy",
        "Category:Tulu_pronunciation_of_the_words_with_Tulu_script",
    )
    search_queries = (
        'intitle:"LL-Q67999865"',
    )
    lex_map = {item["tulu_kannada"]: item["english"] for item in TULU_DICTIONARY}
    os.makedirs(COMMONS_AUDIO_DIR, exist_ok=True)

    titles: List[str] = []
    seen_titles: Set[str] = set()
    for cat in categories:
        cmcont = ""
        while True:
            url = (
                "https://commons.wikimedia.org/w/api.php?action=query&list=categorymembers"
                f"&cmtitle={urllib.parse.quote(cat)}&cmtype=file&cmlimit=500&format=json"
                + (f"&cmcontinue={urllib.parse.quote(cmcont)}" if cmcont else "")
            )
            try:
                data = _commons_json(url)
            except Exception as err:
                print(f"  [Commons Warning] Failed listing {cat}: {err}")
                break
            for item in data.get("query", {}).get("categorymembers", []):
                t = item.get("title", "")
                if t and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
            cmcont = data.get("continue", {}).get("cmcontinue", "")
            if not cmcont:
                break

    for sr in search_queries:
        sroffset = 0
        while True:
            url = (
                "https://commons.wikimedia.org/w/api.php?action=query&list=search"
                f"&srsearch={urllib.parse.quote(sr)}&srnamespace=6&srlimit=500&sroffset={sroffset}&format=json"
            )
            try:
                data = _commons_json(url)
            except Exception as err:
                print(f"  [Commons Warning] Failed searching {sr}: {err}")
                break
            for item in data.get("query", {}).get("search", []):
                t = item.get("title", "")
                if t and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
            next_off = data.get("continue", {}).get("sroffset")
            if next_off is None:
                break
            sroffset = next_off

    # Keep stable ordering (Q34251 / Tcy- first, Q67999865 afterward) so existing IDs stay aligned.
    titles.sort(key=lambda t: (0 if re.match(r"^File:(?:LL-Q34251|Tcy\s*-)", t, flags=re.IGNORECASE) else 1, t))

    # Batch resolve direct file URLs via imageinfo API (chunks of 40)
    url_map: Dict[str, str] = {}
    for i in range(0, len(titles), 40):
        batch = "|".join(titles[i : i + 40])
        info_url = (
            "https://commons.wikimedia.org/w/api.php?action=query&prop=imageinfo&iiprop=url"
            f"&titles={urllib.parse.quote(batch)}&format=json"
        )
        try:
            info = _commons_json(info_url)
            for page in info.get("query", {}).get("pages", {}).values():
                t = page.get("title", "")
                ii = page.get("imageinfo", [])
                if t and ii and ii[0].get("url"):
                    url_map[t] = ii[0]["url"]
        except Exception as err:
            print(f"  [Commons Warning] Failed imageinfo batch: {err}")

    rows: List[Dict[str, str]] = []
    idx_counter = max(0, start_index - 1)
    for title in titles:
        word_kn, src_label = _parse_commons_word_and_speaker(title)
        if not word_kn:
            continue
        norm = " ".join(word_kn.split()).lower()
        if norm in seen_texts:
            continue
        dl_url = url_map.get(title)
        if not dl_url:
            continue

        idx_counter += 1
        audio_id = f"commons_tcy_{idx_counter:03d}"
        out_abs = os.path.join(COMMONS_AUDIO_DIR, f"{audio_id}.wav")
        try:
            if not os.path.isfile(out_abs):
                raw_bytes = None
                for attempt in range(3):
                    time.sleep(2.2 if attempt == 0 else 5.0 * attempt)
                    try:
                        req = urllib.request.Request(dl_url, headers=HEADERS)
                        raw_bytes = urllib.request.urlopen(req, context=SSL_CTX, timeout=30).read()
                        break
                    except urllib.error.HTTPError as he:
                        if he.code == 429 and attempt < 2:
                            continue
                        raise
                samples, sr = sf.read(io.BytesIO(raw_bytes))
                dur = standardize_to_pcm16_wav(samples, sr, out_abs)
            else:
                info = sf.info(out_abs)
                dur = round(float(info.duration), 3)
        except Exception as err:
            print(f"  [Commons Warning] Failed audio download {title}: {err}")
            if os.path.exists(out_abs):
                os.remove(out_abs)
            continue

        if dur < 0.30 or not encode_to_custom_code(word_kn):
            if os.path.exists(out_abs):
                os.remove(out_abs)
            continue

        tig = kannada_to_tigalari(word_kn)
        rom = to_canonical_roman(word_kn)
        if not tig or not rom or not all(ord(c) < 128 for c in rom):
            continue

        seen_texts.add(norm)
        en_gloss = lex_map.get(word_kn) or f"Wikimedia Commons Tulu Audio ({word_kn})"
        rows.append({
            "audio_id": audio_id,
            "audio_path": os.path.relpath(out_abs, ROOT_DIR),
            "duration_sec": f"{dur:.2f}",
            "tulu_kannada": word_kn,
            "tulu_tigalari": tig,
            "tulu_latin": rom,
            "english_translation": en_gloss,
            "source": f"Wikimedia Commons ({src_label})",
        })

    print(f"[Commons Audio] Harvested {len(rows):,} valid 16kHz WAV clips.")
    return rows


def main() -> None:
    baseline_rows: List[Dict[str, str]] = []
    existing_commons_rows: List[Dict[str, str]] = []
    seen_texts: Set[str] = set()
    seen_ids: Set[str] = set()
    max_commons_idx = 0

    if os.path.isfile(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                src = (r.get("source") or "").strip()
                is_commons = "Wikimedia Commons" in src
                if not ("LanguagesHome" in src or "BoLI" in src or is_commons):
                    continue
                rel_p = (r.get("audio_path") or "").strip()
                abs_p = rel_p if os.path.isabs(rel_p) else os.path.join(ROOT_DIR, rel_p)
                if not os.path.isfile(abs_p):
                    continue
                kn = (r.get("tulu_kannada") or "").strip()
                norm = " ".join(kn.split()).lower()
                aid = r.get("audio_id", "")
                if aid in seen_ids:
                    continue
                m_idx = re.match(r"^commons_tcy_(\d+)$", aid)
                if m_idx:
                    max_commons_idx = max(max_commons_idx, int(m_idx.group(1)))
                seen_ids.add(aid)
                if norm:
                    seen_texts.add(norm)
                if is_commons:
                    existing_commons_rows.append(dict(r))
                else:
                    baseline_rows.append(dict(r))

    print(
        f"[*] Preserved baseline recordings: {len(baseline_rows):,} (LanguagesHome + BoLI) "
        f"and {len(existing_commons_rows):,} existing Commons clips"
    )
    vaani_rows = harvest_vaani_tulu(seen_texts)
    commons_rows = existing_commons_rows + harvest_wikimedia_commons_tulu(seen_texts, start_index=max_commons_idx + 1)

    all_rows = baseline_rows + vaani_rows + commons_rows
    fieldnames = [
        "audio_id", "audio_path", "duration_sec",
        "tulu_kannada", "tulu_tigalari", "tulu_latin",
        "english_translation", "source",
    ]
    with open(MANIFEST_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    total_sec = sum(float(r.get("duration_sec") or 0.0) for r in all_rows)
    print("\n" + "=" * 72)
    print("REAL TULU SPEECH MANIFEST EXPANSION COMPLETE")
    print("=" * 72)
    print(f"  Manifest Path      : {MANIFEST_PATH}")
    print(f"  Total Audio Clips  : {len(all_rows):,}")
    print(f"  Total Duration     : {total_sec:.1f} sec ({total_sec / 3600:.2f} hours)")
    print("=" * 72)


if __name__ == "__main__":
    main()
