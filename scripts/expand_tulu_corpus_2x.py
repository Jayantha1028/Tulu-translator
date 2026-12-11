#!/usr/bin/env python3
"""
Tulu 2x Internet Corpus Harvester & Movie/Drama Dialogue Segregator
===================================================================
Harvests verified public Tulu books and linguistic datasets across multiple
Internet sources while strictly segregating movie, cinema, and stage-play
(`nataka`) dialogues into `datasets/subsets/tulu_movie_dialogues.csv`.

Non-dialogue subsets written to `datasets/subsets/`:
  - tulu_hf_opus_parallel.csv   (HuggingFace mi_kh, OPUS translatewiki/wikimedia,
                                 anote-ai LegalRAG, MILE-IISc TuluDocuments)
  - tulu_wikisource_books.csv   (tcy.wikisource.org proofread books, non-drama)
  - tulu_wikipedia_expanded.csv (tcy.wikipedia.org full XML dump, non-drama)
  - tulu_ia_academy_books.csv   (Internet Archive tsa.* & dli.* books, non-drama)

Dialogue-only subset kept completely disjoint from the master corpus:
  - tulu_movie_dialogues.csv    (Wikisource plays, AATA #51/#25/#94/#8,
                                 IA drama & cinema books, cinema quotes)
"""

from __future__ import annotations

import bz2
import csv
import glob
import gzip
import json
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from kannada_tigalari_converter.core import kannada_to_latin, kannada_to_tigalari
from kannada_tigalari_converter.core.paths import DOWNLOADS_DIR, SUBSETS_DIR
from kannada_tigalari_converter.lexicon.romanization_scheme import to_canonical_roman
from kannada_tigalari_converter.nlp.tulu_nmt_pipeline import TuluNMTTrainer
from kannada_tigalari_converter.scrapers.data_cleaner import DataCleaner

EXPANSION_DL_DIR = os.path.join(DOWNLOADS_DIR, "corpus_expansion")

# Reject standard Kannada essays/news that discuss Tulu in Kannada script without Tulu grammar
KANNADA_STOPWORDS_RE = re.compile(
    r"(?:^|\s)(?:"
    r"ಮತ್ತು|ಒಂದು|ಎರಡು|ಮೂರು|ನಾಲ್ಕು|ಅಥವಾ|ಎಂದು|ಎಂಬ|ಎನ್ನುವ|ಆದರೆ|ಹಾಗೂ|ಇದರ|ಅದರ|ಅವರು|ಅವರ|ಇವರು|"
    r"ನಮ್ಮ|ನನಗೆ|ನಿಮಗೆ|ಅದನ್ನು|ಇದನ್ನು|ಇವರನ್ನು|ಇದ್ದಾರೆ|ಇದೆ|ಆಗಿದೆ|ಆಗುತ್ತದೆ|ಆಗುವುದು|ಮಾಡಿದೆ|ಮಾಡುತ್ತಾರೆ|"
    r"ಬಂದಿದೆ|ಹೋದರು|ತಿಳಿಸಿದರು|ಹೇಳಿದರು|ಬಗ್ಗೆ|ಕುರಿತು|ಹಾಗೆಯೇ|ಆದ್ದರಿಂದ|ಯಾವುದೇ|ಪ್ರತಿಯೊಂದು|ಕಾಣಿಕೆಯಾಗಿ"
    r")(?:\s|$|[.,?!])"
)
KANNADA_INFLECTION_RE = re.compile(r"(?:ದಲ್ಲಿ|ನಲ್ಲಿ|ಯಲ್ಲಿ|ನ್ನು|ಗಳೆಲ್ಲ|ಗಳನ್ನು|ಗಳಿಗೆ)(?:\s|$|[.,?!])")

# Positive Tulu morphological/lexical markers
TULU_MARKER_RE = re.compile(
    r"(?:ಉಂಡು|ಇತ್ತ್ಂಡ್|ಬತ್ತ್ಂಡ್|ಆಪುಂಡು|ಇಪ್ಪುಂಡು|ಆತ್ಂಡ್|ಆತ್‌?ಜಿ|ಇಜ್ಜಿ|ಬೋಡು|ಬಲ್ಲಿ|ಪಾತೆರ|"
    r"ಪಂಡೆ|ಪನ್ಪ|ಮಲ್ತ|ಮಲ್ಪು|ಬೊಕ್ಕ|ಬುಕ್ಕ|ಬುಕ್ಕೊ|ಒಂಜಿ|ರಡ್ಡ್|ಮೂಜಿ|ನಾಲ್|ಯಾನ್|ಎಂಕ್|ಎನ್ನ|ಎಂಕುಲು|"
    r"ಈರ್|ಈರೆ|ಅಕುಲು|ಆಕುಲು|ಮೊಕುಲು|ಜೋಕುಲು|ದಾದ|ದಾಯೆ|ಎಂಚ|ಒಲ್ಪ|ಏತ್|ಇನಿ|ಎಲ್ಲೆ|ಕೋಡೆ|ಪೊರ್ಲು|"
    r"ಎಡ್ಡೆ|ಸೊಲ್ಮೆ|ಇಲ್ಲಡ್|ಇಲ್ಲಗ್|ಕುಡ್ಲ|ಅತ್ತಾ|ಅಂದ್|ದಾನೆ|ಬಲೆ|ಪೋಲೆ|ತೂಲೆ|ಬರ್ಪೆ|ಪೋಪೆ|ಕೊರ್ಪೆ|"
    r"\w+(?:ುಂಡು|್ಂಡ್|ೆರ್|ೆಗ್|ೆನ್|ೊಡು|ೊಲು|ುಲು|ರ್ದ್|್‌?ದ್))"
)

# Common IA DjVu OCR corruption patterns / non-Kannada junk chars
BAD_TEXT_SYMBOLS_RE = re.compile(r"[0-9A-Za-z೦-೯\\|/~*^@#$%_+={}<>\[\]]")
IA_DJVU_OCR_GARBLE_RE = re.compile(r"(?:[ಕ-ಹ]್ಹ|[ಕ-ಹ]್ಚ|ಕ್ಹ|ಡ್ಹ|ತ್ಹ|ಪ್ಯ್|ಚ್ಹ|ಕ್ಷೆನ|ತುಚು)")
DRAMA_TITLE_KEYWORDS = (
    "ನಾಟಕ", "ರಂಗ", "ಸಿನಿಮಾ", "ಚಲನಚಿತ್ರ", "ಯಕ್ಷಗಾನ", "natak", "drama",
    "cinema", "sinima", "ranga", "play", "theatre", "theater", "film",
)
EDITORIAL_BOILERPLATE_RE = re.compile(
    r"^(?:ಪರಿವಿಡಿ|ಮುನ್ನುಡಿ|ಪ್ರಸ್ತಾವನೆ|ಅಧ್ಯಕ್ಷೆರೆನ ಪಾತೆರ|ಪ್ರಕಾಶಕೆರ್|ಲೇಖಕೆರ್|ಸಂಪಾದಕೆರ್|ಅಧ್ಯಾಯ|ಪುಟ|ಸೂಚಿ|ಕೃತಜ್ಞತೆ)$"
)
SPEAKER_LINE_RE = re.compile(r"^([^\s:]{2,20}(?:\s+[^\s:]{1,14})?)\s*:\s*(.+)$")


def is_clean_tigalari_text(tig: str) -> bool:
    """Matches SSOT character whitelist for Unicode 16.0 Tigalari outputs."""
    if not tig or not tig.strip():
        return False
    has_tig = False
    for ch in tig:
        cp = ord(ch)
        if 0x11380 <= cp <= 0x113FF:
            has_tig = True
        elif cp == 0x0020 or (0x0021 <= cp <= 0x007E and not ch.isalnum()):
            continue
        elif 0x0964 <= cp <= 0x0965 or cp in (0x200C, 0x200D):
            continue
        else:
            return False
    return has_tig


def clean_wiki_markup(raw_text: str) -> str:
    """Strips MediaWiki templates, tables, links, refs, and formatting safely."""
    txt = re.sub(r"<!--.*?-->", " ", raw_text, flags=re.DOTALL)
    txt = re.sub(r"<noinclude>.*?</noinclude>", " ", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<ref[^>]*>.*?</ref>", " ", txt, flags=re.DOTALL | re.IGNORECASE)
    for _ in range(4):
        txt = re.sub(r"\{\{[^{}]*\}\}", " ", txt)
    txt = re.sub(r"\{\|.*?\|\}", " ", txt, flags=re.DOTALL)
    txt = re.sub(r"\[\[(?:File|Image|ಚಿತ್ರ|Category|ವರ್ಗ|ವರ್ಗೊ):[^\]]+\]\]", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", txt)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"https?://\S+", " ", txt)
    txt = re.sub(r"'{2,5}", "", txt)
    txt = re.sub(r"^=+\s*|\s*=+$", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"^\*+\s*|^#+\s*", "", txt, flags=re.MULTILINE)
    return txt


def is_benchmark_overlap(
    kn: str,
    en: str,
    bench_kn: Set[str],
    bench_rom: Set[str],
    bench_en: Set[str],
) -> bool:
    """Prevents any FLORES-200 evaluation sentence from leaking into training corpora."""
    if kn:
        norm_k = TuluNMTTrainer._norm_text(kn)
        if norm_k in bench_kn:
            return True
        norm_r = TuluNMTTrainer._norm_text(to_canonical_roman(kn))
        if norm_r in bench_rom:
            return True
    if en and TuluNMTTrainer._norm_text(en) in bench_en:
        return True
    return False


def validate_and_convert_tulu(
    text: str,
    *,
    min_chars: int = 8,
    max_chars: int = 110,
    min_words: int = 2,
    min_kannada_ratio: float = 0.70,
    min_tulu_markers: int = 1,
    strict_ocr: bool = False,
) -> Optional[Tuple[str, str, str, str]]:
    """
    Validates authentic Kannada-script Tulu text and converts it to
    (clean_kannada, tulu_tigalari, tulu_latin, fingerprint).
    """
    if not text:
        return None
    cleaned = DataCleaner.clean_text(text)
    # Remove leading/trailing stray quotes/dashes after cleanup
    cleaned = cleaned.strip(" -—–\"'`.,:;!?()[]{}")
    cleaned = " ".join(cleaned.split())
    if not (min_chars <= len(cleaned) <= max_chars):
        return None
    if len(cleaned.split()) < min_words:
        return None
    if BAD_TEXT_SYMBOLS_RE.search(cleaned):
        return None
    if strict_ocr and IA_DJVU_OCR_GARBLE_RE.search(cleaned):
        return None
    if cleaned.count("(") != cleaned.count(")") or '"' in cleaned and cleaned.count('"') % 2 != 0:
        return None
    if EDITORIAL_BOILERPLATE_RE.match(cleaned):
        return None
    if KANNADA_STOPWORDS_RE.search(cleaned) or KANNADA_INFLECTION_RE.search(cleaned):
        return None

    kn_chars = sum(1 for c in cleaned if "\u0C80" <= c <= "\u0CFF")
    if (kn_chars / len(cleaned)) < min_kannada_ratio:
        return None
    if min_tulu_markers > 0 and len(TULU_MARKER_RE.findall(cleaned)) < min_tulu_markers:
        return None

    ok, _ = DataCleaner.is_valid_tulu_kannada(
        cleaned, min_words=min_words, min_chars=min_chars,
        max_chars=max_chars, min_kannada_ratio=min_kannada_ratio,
    )
    if not ok:
        return None

    tig = kannada_to_tigalari(cleaned)
    if not is_clean_tigalari_text(tig):
        return None
    lat = to_canonical_roman(cleaned)
    if not lat or not all(ord(c) < 128 for c in lat):
        return None

    fp = DataCleaner.compute_fingerprint(cleaned)
    if not fp:
        return None
    return cleaned, tig, lat, fp


def _segment_clean_lines(raw_text: str) -> Iterable[str]:
    """Splits clean prose into sentence-level spans."""
    for seg in re.split(r"[.?!।॥\n\r]+", raw_text):
        s = " ".join(seg.split()).strip()
        if s:
            yield s


def extract_movie_and_drama_dialogues(
    bench_sets: Tuple[Set[str], Set[str], Set[str]],
    existing_corpus_fps: Set[str],
) -> Tuple[List[Dict[str, str]], Set[str]]:
    """
    Extracts Tulu movie/cinema/stage-drama dialogues into an isolated dataset
    and returns `(rows, dialogue_fingerprints)`.
    """
    bench_kn, bench_rom, bench_en = bench_sets
    rows: List[Dict[str, str]] = []
    seen_fps: Set[str] = set()

    def try_add_dialogue(
        source_title: str,
        genre: str,
        speaker: str,
        raw_body: str,
        en_gloss: str = "",
        strict_ocr: bool = False,
        min_markers: int = 1,
    ) -> None:
        # Remove inline stage directions inside [...] before validating spoken text
        stripped = re.sub(r"\[[^\]]{1,100}\]", " ", raw_body)
        stripped = " ".join(stripped.split())
        conv = validate_and_convert_tulu(
            stripped,
            min_chars=8,
            max_chars=145,
            min_words=2,
            min_kannada_ratio=0.72,
            min_tulu_markers=min_markers,
            strict_ocr=strict_ocr,
        )
        if not conv:
            return
        kn, tig, lat, fp = conv
        if fp in seen_fps:
            return
        if is_benchmark_overlap(kn, en_gloss, bench_kn, bench_rom, bench_en):
            return
        seen_fps.add(fp)
        clean_spk = re.sub(r"[\[\]\(\)0-9]", "", speaker).strip(" .:-")
        if clean_spk and not all(("\u0C80" <= c <= "\u0CFF") or c.isspace() for c in clean_spk):
            clean_spk = ""
        rows.append({
            "id": str(len(rows) + 1),
            "source_title": source_title,
            "genre": genre,
            "speaker": clean_spk or "Unknown",
            "dialogue_kannada": kn,
            "dialogue_tigalari": tig,
            "dialogue_latin": lat,
            "english_translation": en_gloss or f"{genre} (Tulu)",
        })

    # 1. Wikisource Proofread Drama Pages (`ತುಳು ರಂಗ ನಾಟಕೊಲು ಗೊಂಚಿಲ್ - ರಡ್ದ್.pdf`, `ನಾಟಕ`, etc.)
    ws_path = os.path.join(EXPANSION_DL_DIR, "wiki", "tcywikisource-latest-pages-articles.xml.bz2")
    if os.path.isfile(ws_path):
        with bz2.open(ws_path, "rb") as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag.endswith("page"):
                    ns = elem.findtext("{*}ns")
                    title = elem.findtext("{*}title") or ""
                    txt = elem.findtext(".//{*}text") or ""
                    if ns in ("0", "250") and any(k in title.lower() for k in ("ನಾಟಕ", "ರಂಗ", "ಸಿನಿಮಾ", "ಯಕ್ಷಗಾನ")):
                        cleaned = clean_wiki_markup(txt)
                        book_title = title.split(":")[1].split("/")[0] if ":" in title else title
                        # Group line wraps until sentence boundary or speaker change
                        buf_spk = ""
                        buf_lines: List[str] = []
                        for raw_ln in cleaned.splitlines():
                            ln = " ".join(raw_ln.split()).strip()
                            if not ln:
                                continue
                            m = SPEAKER_LINE_RE.match(ln)
                            if m:
                                if buf_lines:
                                    for sent in _segment_clean_lines(" ".join(buf_lines)):
                                        try_add_dialogue(book_title, "Stage Play Script (Wikisource)", buf_spk, sent)
                                buf_spk = m.group(1).strip()
                                buf_lines = [m.group(2).strip()]
                            else:
                                buf_lines.append(ln)
                                if ln.endswith((".", "?", "!", "।", "॥")):
                                    for sent in _segment_clean_lines(" ".join(buf_lines)):
                                        try_add_dialogue(book_title, "Stage Play Script (Wikisource)", buf_spk, sent)
                                    buf_lines = []
                        if buf_lines:
                            for sent in _segment_clean_lines(" ".join(buf_lines)):
                                try_add_dialogue(book_title, "Stage Play Script (Wikisource)", buf_spk, sent)
                    elem.clear()

    # 2. AATA Drama & Cinema OCR Books (`#51 Giddi Drama`, `#25 Ekka Saka`, `#94 Natakada Birse`, `#8 Rani Abbakka`)
    aata_sources = [
        ("aatana_51_giddi_drama.txt", "Giddi Drama (AATA #51)", "Stage Play Dialogue", 7),
        ("aatana_25_ekka_saka_sinima.txt", "Ekka Saka Sinimada Padokulu (AATA #25)", "Cinema Dialogue & Song", 10),
        ("aatana_94_natakada_birse.txt", "Natakada Birse Ananda Shetty (AATA #94)", "Stage Drama Monologue/Line", 8),
    ]
    for fn, title, genre, skip_pages in aata_sources:
        fpath = os.path.join(EXPANSION_DL_DIR, "aatana", fn)
        if not os.path.isfile(fpath):
            continue
        raw = open(fpath, "r", encoding="utf-8").read()
        pages = raw.split("=== PAGE ")
        for pg in pages[skip_pages:]:
            for ln in pg.splitlines():
                ln_clean = " ".join(ln.split()).strip()
                if not ln_clean:
                    continue
                m = SPEAKER_LINE_RE.match(ln_clean)
                spk, body = (m.group(1).strip(), m.group(2).strip()) if m else ("", ln_clean)
                for sent in _segment_clean_lines(body):
                    try_add_dialogue(title, genre, spk, sent, strict_ocr=True)

    abbakka_csv = os.path.join(SUBSETS_DIR, "aatana_ocr_ullal_abbakka.csv")
    if os.path.isfile(abbakka_csv):
        with open(abbakka_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                kn = (r.get("kannada") or "").strip()
                m = re.match(r"^([^\s\-]{2,15})\s*[-–:]\s*(.+)$", kn)
                spk, body = (m.group(1).strip(), m.group(2).strip()) if m else ("", kn)
                try_add_dialogue("Ullal Rani Abbakka (AATA #8)", "Historical Drama Line", spk, body, strict_ocr=True)

    # 3. Internet Archive Drama & Cinema Anthology Books (`tsa.*`)
    ia_txt_dir = os.path.join(EXPANSION_DL_DIR, "ia", "txt")
    ia_catalog_path = os.path.join(EXPANSION_DL_DIR, "ia", "ia_catalog.json")
    title_map: Dict[str, str] = {}
    if os.path.isfile(ia_catalog_path):
        for d in json.load(open(ia_catalog_path, "r", encoding="utf-8")).get("docs", []):
            title_map[d["identifier"]] = str(d.get("title") or d["identifier"])

    for p in sorted(glob.glob(os.path.join(ia_txt_dir, "*_djvu.txt"))):
        ident = os.path.basename(p).replace("_djvu.txt", "")
        raw_title = title_map.get(ident, ident)
        blob = (ident + " " + raw_title).lower()
        if any(ex in blob for ex in ("rangaryer", "ekikarana", "dalitho")):
            continue
        if not any(k in blob for k in ("natak", "drama", "cinema", "sinima", "ranga", "padokulu", "play")):
            continue
        genre = "Tulu Cinema Discourse & Lines" if ("cinema" in blob or "sinima" in blob) else "Stage Play Dialogue (IA TSA)"
        txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        for ln in txt.splitlines():
            ln_clean = " ".join(ln.split()).strip()
            m = SPEAKER_LINE_RE.match(ln_clean)
            if m:
                spk, body = m.group(1).strip(), m.group(2).strip()
                for sent in _segment_clean_lines(body):
                    try_add_dialogue(raw_title, genre, spk, sent, strict_ocr=True, min_markers=1)
            else:
                for sent in _segment_clean_lines(ln_clean):
                    if '"' in sent or "!" in sent or "?" in sent or len(TULU_MARKER_RE.findall(sent)) >= 2:
                        try_add_dialogue(raw_title, genre, "", sent, strict_ocr=True, min_markers=1)

    # Write separated movie & drama dialogue dataset
    out_path = os.path.join(SUBSETS_DIR, "tulu_movie_dialogues.csv")
    fieldnames = [
        "id", "source_title", "genre", "speaker",
        "dialogue_kannada", "dialogue_tigalari", "dialogue_latin", "english_translation",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[+] Wrote {len(rows):,} segregated movie/drama dialogue lines -> {out_path}")
    return rows, seen_fps


def _write_subset_csv(out_path: str, records: List[Dict[str, str]]) -> None:
    """Writes standardized non-dialogue subset CSV."""
    fieldnames = [
        "id", "corpus_source", "category_or_domain",
        "tulu_kannada", "tulu_tigalari", "tulu_latin", "english_translation",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, r in enumerate(records, 1):
            writer.writerow({
                "id": idx,
                "corpus_source": r["corpus_source"],
                "category_or_domain": r["category_or_domain"],
                "tulu_kannada": r["tulu_kannada"],
                "tulu_tigalari": r["tulu_tigalari"],
                "tulu_latin": r["tulu_latin"],
                "english_translation": r["english_translation"],
            })


def harvest_non_dialogue_subsets(
    bench_sets: Tuple[Set[str], Set[str], Set[str]],
    dialogue_fps: Set[str],
    baseline_fps: Set[str],
) -> Dict[str, int]:
    """Harvests verified non-dialogue Internet datasets and books into `datasets/subsets/`."""
    bench_kn, bench_rom, bench_en = bench_sets
    global_seen_fps: Set[str] = set(dialogue_fps) | set(baseline_fps)
    stats: Dict[str, int] = {}

    def try_build_record(
        kn_raw: str,
        en_raw: str,
        source: str,
        category: str,
        *,
        strict_ocr: bool = False,
        min_markers: int = 1,
        min_chars: int = 10,
        min_words: int = 2,
        max_chars: int = 92,
    ) -> Optional[Dict[str, str]]:
        conv = validate_and_convert_tulu(
            kn_raw,
            min_chars=min_chars,
            max_chars=max_chars,
            min_words=min_words,
            min_kannada_ratio=0.68 if en_raw else 0.75,
            min_tulu_markers=min_markers,
            strict_ocr=strict_ocr,
        )
        if not conv:
            return None
        kn, tig, lat, fp = conv
        if fp in global_seen_fps:
            return None
        en_clean = " ".join((en_raw or "").split()).strip()
        if is_benchmark_overlap(kn, en_clean, bench_kn, bench_rom, bench_en):
            return None
        if en_clean and len(en_clean) > 130:
            en_clean = en_clean[:127].rstrip() + "..."
        global_seen_fps.add(fp)
        return {
            "corpus_source": source,
            "category_or_domain": category,
            "tulu_kannada": kn,
            "tulu_tigalari": tig,
            "tulu_latin": lat,
            "english_translation": en_clean or f"Tulu prose ({source})",
        }

    # ── 1. HuggingFace + OPUS + GitHub Parallel/Curated Subset ──────────────
    par_records: List[Dict[str, str]] = []

    # 1a. HF Sankyhugging123/mi_kh_tulu_dataset (train + val + test, zero FLORES leakage)
    for split_name in ("train", "val", "test"):
        tsv_path = os.path.join(EXPANSION_DL_DIR, "hf", f"mi_kh_{split_name}.tsv")
        if not os.path.isfile(tsv_path):
            continue
        with open(tsv_path, "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                en_s, kn_s = parts[0].strip(), parts[1].strip()
                if not en_s or not all(ord(c) < 128 or c in "—–‘’“”" for c in en_s):
                    continue
                rec = try_build_record(
                    kn_s, en_s,
                    source="HF mi_kh_tulu_dataset",
                    category="Parallel English-Tulu (HF)",
                    min_markers=0,
                    max_chars=125,
                )
                if rec:
                    par_records.append(rec)

    # 1b. OPUS translatewiki v2026-07-01
    tw_zip = os.path.join(EXPANSION_DL_DIR, "opus", "translatewiki_en-tcy.txt.zip")
    if os.path.isfile(tw_zip):
        with zipfile.ZipFile(tw_zip) as zf:
            en_lines = zf.read("translatewiki.en-tcy.en").decode("utf-8", errors="ignore").splitlines()
            tcy_lines = zf.read("translatewiki.en-tcy.tcy").decode("utf-8", errors="ignore").splitlines()
            for en_s, kn_s in zip(en_lines, tcy_lines):
                rec = try_build_record(
                    kn_s, en_s,
                    source="OPUS translatewiki v2026-07-01",
                    category="Parallel Localization (OPUS)",
                    min_markers=0,
                    max_chars=110,
                )
                if rec:
                    par_records.append(rec)

    # 1c. OPUS wikimedia v20260327 (parallel + monolingual)
    wm_zip = os.path.join(EXPANSION_DL_DIR, "opus", "wikimedia_en-tcy.txt.zip")
    if os.path.isfile(wm_zip):
        with zipfile.ZipFile(wm_zip) as zf:
            en_fn = next((n for n in zf.namelist() if n.endswith(".en")), None)
            tcy_fn = next((n for n in zf.namelist() if n.endswith(".tcy")), None)
            if en_fn and tcy_fn:
                en_l = zf.read(en_fn).decode("utf-8", errors="ignore").splitlines()
                tcy_l = zf.read(tcy_fn).decode("utf-8", errors="ignore").splitlines()
                for en_s, kn_s in zip(en_l, tcy_l):
                    rec = try_build_record(
                        kn_s, en_s,
                        source="OPUS wikimedia v20260327",
                        category="Parallel Wikimedia (OPUS)",
                        min_markers=0,
                        max_chars=110,
                    )
                    if rec:
                        par_records.append(rec)

    wm_gz = os.path.join(EXPANSION_DL_DIR, "opus", "wikimedia_tcy.txt.gz")
    if os.path.isfile(wm_gz):
        with gzip.open(wm_gz, "rt", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                rec = try_build_record(
                    ln, "Tulu Wikimedia sentence (OPUS)",
                    source="OPUS wikimedia v20260327",
                    category="Tulu Monolingual (OPUS)",
                    min_markers=1,
                    max_chars=100,
                )
                if rec:
                    par_records.append(rec)

    # 1d. GitHub anote-ai/Research-TuluLegalRAG
    for fn in ("tulu_legal_60_consolidated.jsonl", "tulu_legal_20_consolidated.jsonl"):
        lp = os.path.join(EXPANSION_DL_DIR, "github", "legalrag", fn)
        if not os.path.isfile(lp):
            continue
        with open(lp, "r", encoding="utf-8") as f:
            for ln in f:
                try:
                    item = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                rec = try_build_record(
                    item.get("tulu_kannada", ""),
                    item.get("english_gloss", ""),
                    source="GitHub Research-TuluLegalRAG",
                    category="Parallel Legal Tulu",
                    min_markers=0,
                    max_chars=125,
                )
                if rec:
                    par_records.append(rec)

    # 1e. GitHub MILE-IISc/TuluDocuments PAGE XML groundtruth
    xml_dir = os.path.join(EXPANSION_DL_DIR, "github", "tuludocs_xml")
    for xp in sorted(glob.glob(os.path.join(xml_dir, "*.xml"))):
        try:
            root = ET.parse(xp).getroot()
        except ET.ParseError:
            continue
        block_texts: List[str] = []
        for blk in root.findall(".//{*}block"):
            words = [
                (w.attrib.get("unicode") or "").strip()
                for w in blk.findall(".//{*}word")
                if (w.attrib.get("unicode") or "").strip()
            ]
            if words:
                block_texts.append(" ".join(words))
        for sent in _segment_clean_lines("\n".join(block_texts)):
            rec = try_build_record(
                sent, "Tulu literary book page (MILE-IISc)",
                source="GitHub MILE-IISc TuluDocuments",
                category="Tulu Books (MILE-IISc)",
                min_markers=1,
                max_chars=105,
            )
            if rec:
                par_records.append(rec)

    _write_subset_csv(os.path.join(SUBSETS_DIR, "tulu_hf_opus_parallel.csv"), par_records)
    stats["tulu_hf_opus_parallel.csv"] = len(par_records)

    # ── 2. Tulu Wikisource Books (excluding drama/cinema pages) ──────────────
    ws_records: List[Dict[str, str]] = []
    ws_path = os.path.join(EXPANSION_DL_DIR, "wiki", "tcywikisource-latest-pages-articles.xml.bz2")
    if os.path.isfile(ws_path):
        with bz2.open(ws_path, "rb") as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag.endswith("page"):
                    ns = elem.findtext("{*}ns")
                    title = elem.findtext("{*}title") or ""
                    txt = elem.findtext(".//{*}text") or ""
                    if ns in ("0", "250") and "#redirect" not in txt.lower()[:30]:
                        low_t = title.lower()
                        if not any(k in low_t for k in DRAMA_TITLE_KEYWORDS):
                            book_label = title.split(":")[1].split("/")[0] if ":" in title else title
                            cleaned = clean_wiki_markup(txt)
                            for sent in _segment_clean_lines(cleaned):
                                rec = try_build_record(
                                    sent,
                                    "Tulu book prose",
                                    source=f"Tulu Wikisource ({book_label[:24]})",
                                    category="Tulu Books (Wikisource)",
                                    min_markers=1,
                                    min_chars=12,
                                    min_words=2,
                                    max_chars=78,
                                )
                                if rec:
                                    ws_records.append(rec)
                    elem.clear()
    _write_subset_csv(os.path.join(SUBSETS_DIR, "tulu_wikisource_books.csv"), ws_records)
    stats["tulu_wikisource_books.csv"] = len(ws_records)

    # ── 3. Tulu Wikipedia Expanded Dump (excluding cinema/drama topics) ───────
    wiki_records: List[Dict[str, str]] = []
    wiki_path = os.path.join(EXPANSION_DL_DIR, "wiki", "tcywiki-latest-pages-articles.xml.bz2")
    if os.path.isfile(wiki_path):
        with bz2.open(wiki_path, "rb") as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag.endswith("page"):
                    ns = elem.findtext("{*}ns")
                    title = elem.findtext("{*}title") or ""
                    txt = elem.findtext(".//{*}text") or ""
                    if ns == "0" and "#redirect" not in txt.lower()[:30] and "#ಪುನರ್ನಿರ್ದೇಶನ" not in txt[:30]:
                        low_t = title.lower()
                        if not any(k in low_t for k in DRAMA_TITLE_KEYWORDS):
                            cleaned = clean_wiki_markup(txt)
                            for sent in _segment_clean_lines(cleaned):
                                rec = try_build_record(
                                    sent,
                                    "Tulu wiki prose",
                                    source=f"Tulu Wikipedia ({title[:24]})",
                                    category="Tulu Encyclopedia (Wikipedia)",
                                    min_markers=1,
                                    min_chars=12,
                                    min_words=2,
                                    max_chars=78,
                                )
                                if rec:
                                    wiki_records.append(rec)
                    elem.clear()
    _write_subset_csv(os.path.join(SUBSETS_DIR, "tulu_wikipedia_expanded.csv"), wiki_records)
    stats["tulu_wikipedia_expanded.csv"] = len(wiki_records)

    # ── 4. Internet Archive Karnataka Tulu Sahitya Academy (non-drama books) ─
    ia_records: List[Dict[str, str]] = []
    ia_txt_dir = os.path.join(EXPANSION_DL_DIR, "ia", "txt")
    ia_catalog_path = os.path.join(EXPANSION_DL_DIR, "ia", "ia_catalog.json")
    title_map: Dict[str, str] = {}
    if os.path.isfile(ia_catalog_path):
        for d in json.load(open(ia_catalog_path, "r", encoding="utf-8")).get("docs", []):
            title_map[d["identifier"]] = str(d.get("title") or d["identifier"])

    for p in sorted(glob.glob(os.path.join(ia_txt_dir, "*_djvu.txt"))):
        ident = os.path.basename(p).replace("_djvu.txt", "")
        raw_title = title_map.get(ident, ident)
        blob = (ident + " " + raw_title).lower()
        if any(k in blob for k in DRAMA_TITLE_KEYWORDS):
            continue
        raw_txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        for sent in _segment_clean_lines(raw_txt):
            rec = try_build_record(
                sent,
                "Tulu academy prose",
                source=f"IA TSA ({raw_title[:24]})",
                category="Tulu Books (Internet Archive TSA)",
                strict_ocr=True,
                min_markers=2,
                min_chars=12,
                min_words=2,
                max_chars=76,
            )
            if rec:
                ia_records.append(rec)
    _write_subset_csv(os.path.join(SUBSETS_DIR, "tulu_ia_academy_books.csv"), ia_records)
    stats["tulu_ia_academy_books.csv"] = len(ia_records)

    return stats


def main() -> None:
    os.makedirs(SUBSETS_DIR, exist_ok=True)
    bench_sets = TuluNMTTrainer._benchmark_exclusion_sets()

    # Load existing master fingerprints so new subsets are strictly non-duplicating additions
    master_csv = os.path.join(ROOT_DIR, "datasets", "tulu_master_consolidated_corpus.csv")
    baseline_fps: Set[str] = set()
    if os.path.isfile(master_csv):
        with open(master_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fp = DataCleaner.compute_fingerprint(r.get("tulu_kannada", ""))
                if fp:
                    baseline_fps.add(fp)
    print(f"[*] Existing master fingerprints loaded: {len(baseline_fps):,}")

    _, dialogue_fps = extract_movie_and_drama_dialogues(bench_sets, baseline_fps)
    stats = harvest_non_dialogue_subsets(bench_sets, dialogue_fps, baseline_fps)

    print("\n" + "=" * 72)
    print("TULU 2x EXPANSION HARVEST SUMMARY (NON-DIALOGUE + DIALOGUE DISJOINT)")
    print("=" * 72)
    total_new = sum(stats.values())
    for k, v in stats.items():
        print(f"  {k:34s} : {v:>8,}")
    print(f"  {'Total NEW non-dialogue records':34s} : {total_new:>8,}")
    print(f"  {'tulu_movie_dialogues.csv (separate)':34s} : {len(dialogue_fps):>8,}")
    print("=" * 72)


if __name__ == "__main__":
    main()
