"""
Tulu-Tigalari & Kannada Transliteration, Morphological Engine, ASR & NMT Suite
=============================================================================
Modular Layered Architecture (Zero-Latency Lazy Submodule Loading):
- .core     : Script conversion (Kannada <-> Unicode 16.0 Tigalari <-> Latin), Phonetic Codec, Paths
- .lexicon  : Tulu dictionaries, historical 1886 lexicon, 250 & 1,000 word corpora
- .nlp      : Morphological parsing, translation, tokenization, NMT & SLM alignment
- .asr      : Speech-to-Text (Whisper LoRA + Discrete Phonetic CTC), 16kHz audio, TTS
- .scrapers : Continuous web harvesters, AATA OCR collector, and NFC data cleaner
- .vision   : Document OCR, entity extraction, and Magic Slate stroke recognition
"""

import importlib
from typing import Any, Dict, Tuple

# Layer 0 (.core) is pure Python stdlib and loads in <10ms
from . import core
from .core import (
    kannada_to_tigalari,
    tigalari_to_kannada,
    inspect_codepoints,
    latin_to_kannada,
    kannada_to_latin,
    transliterate,
    detect_script,
    latin_to_tigalari,
    tigalari_to_latin,
    KANNADA_TO_TIGALARI,
    TIGALARI_TO_KANNADA,
    SCRIPT_MODE_UNICODE,
    SCRIPT_MODE_CUSTOM,
    AVAILABLE_SCRIPT_MODES,
    unicode_to_custom,
    custom_to_unicode,
    is_unicode_tigalari,
    is_custom_tigalari,
    detect_tigalari_mode,
    get_available_script_modes,
    TuluPhoneticCodec,
    TuluSymbol,
    encode_to_custom_code,
    decode_from_custom_code,
)

# Submodules loaded lazily on first attribute access (eliminates 6-7s PyTorch/PIL startup penalty)
_SUBMODULES = {"lexicon", "nlp", "asr", "scrapers", "vision"}

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Lexicon
    "TULU_DICTIONARY": (".lexicon", "TULU_DICTIONARY"),
    "lookup_tulu": (".lexicon", "lookup_tulu"),
    "HISTORICAL_TULU_CORPUS": (".lexicon", "HISTORICAL_TULU_CORPUS"),
    "search_historical_dictionary": (".lexicon", "search_historical_dictionary"),
    "WORDS_250_DATASET": (".lexicon", "WORDS_250_DATASET"),
    "WORDS_1000_DATASET": (".lexicon", "WORDS_1000_DATASET"),
    "export_all_csvs": (".lexicon", "export_all_csvs"),
    # NLP
    "FullSentenceTranslator": (".nlp", "FullSentenceTranslator"),
    "TranslationResult": (".nlp", "TranslationResult"),
    "NeuralTuluTranslator": (".nlp", "NeuralTuluTranslator"),
    "NeuralTranslationResult": (".nlp", "NeuralTranslationResult"),
    "morphological_analyze": (".nlp", "morphological_analyze"),
    "analyze_sentence": (".nlp", "analyze_sentence"),
    "lemmatize": (".nlp", "lemmatize"),
    "pos_tag": (".nlp", "pos_tag"),
    "decline_noun": (".nlp", "decline_noun"),
    "conjugate_verb": (".nlp", "conjugate_verb"),
    "export_analysis_to_dicts": (".nlp", "export_analysis_to_dicts"),
    "POS": (".nlp", "POS"),
    "Case": (".nlp", "Case"),
    "Tense": (".nlp", "Tense"),
    "Person": (".nlp", "Person"),
    "Number": (".nlp", "Number"),
    "Mood": (".nlp", "Mood"),
    "MorphAnalysis": (".nlp", "MorphAnalysis"),
    "DeclensionTable": (".nlp", "DeclensionTable"),
    "ConjugationTable": (".nlp", "ConjugationTable"),
    "TuluNMTConfig": (".nlp", "TuluNMTConfig"),
    "TuluMonolingualProcessor": (".nlp", "TuluMonolingualProcessor"),
    "ParallelCorpusBuilder": (".nlp", "ParallelCorpusBuilder"),
    "NMTMetrics": (".nlp", "NMTMetrics"),
    "load_nmt_benchmark_corpus": (".nlp", "load_nmt_benchmark_corpus"),
    # ASR
    "AudioPreprocessor": (".asr", "AudioPreprocessor"),
    "SyntheticTuluAudioGenerator": (".asr", "SyntheticTuluAudioGenerator"),
    "TuluSpeechRecognizer": (".asr", "TuluSpeechRecognizer"),
    "TuluASRResult": (".asr", "TuluASRResult"),
    "TuluASRTrainer": (".asr", "TuluASRTrainer"),
    "train_tulu_asr": (".asr", "train_tulu_asr"),
    "TuluPhoneticAcousticModel": (".asr", "TuluPhoneticAcousticModel"),
    "TuluPhoneticASRTrainer": (".asr", "TuluPhoneticASRTrainer"),
    "TuluPhoneticASRInference": (".asr", "TuluPhoneticASRInference"),
    # Scrapers
    "TuluWikiHarvester": (".scrapers", "TuluWikiHarvester"),
    "WiktionaryTuluHarvester": (".scrapers", "WiktionaryTuluHarvester"),
    "export_harvested_to_csv": (".scrapers", "export_harvested_to_csv"),
    "ContinuousScraper": (".scrapers", "ContinuousScraper"),
    "ScraperCheckpoint": (".scrapers", "ScraperCheckpoint"),
    "DataCleaner": (".scrapers", "DataCleaner"),
    "DeduplicatedDataset": (".scrapers", "DeduplicatedDataset"),
    "get_catalog": (".scrapers", "get_catalog"),
    "search_books": (".scrapers", "search_books"),
    "download_book_pdf": (".scrapers", "download_book_pdf"),
    "ocr_pdf_pages": (".scrapers", "ocr_pdf_pages"),
    "process_book_to_corpus": (".scrapers", "process_book_to_corpus"),
    # Vision & OCR
    "extract_text_from_image": (".vision", "extract_text_from_image"),
    "extract_entities_from_text": (".vision", "extract_entities_from_text"),
    "ocr_and_translate_document": (".vision", "ocr_and_translate_document"),
    "preprocess_document_image": (".vision", "preprocess_document_image"),
    "CharacterStrokeRecognizer": (".vision", "CharacterStrokeRecognizer"),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_EXPORTS:
        mod_path, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "core",
    "lexicon",
    "nlp",
    "asr",
    "scrapers",
    "vision",
    *core.__all__,
    *_LAZY_EXPORTS.keys(),
]
