# Tulu-Tigalari & Kannada Transliterator (ತುಳು ಅನುವಾದಕ)

An experimental Python library, CLI, and Web Transliterator toolkit for the **Tulu Dravidian Language** (ತುಳು ಬಾಸೆ), supporting official **Unicode 16.0** character definitions (`U+11380` – `U+113FF`), Baraha/ITRANS phonetic keyboard mapping inspired by [AATA Transliterator (aatana.org/transliterate)](https://aatana.org/transliterate/), offline speech/NMT prototypes, and LLM data preparation.

---

## 🚀 Key Features & Capabilities

### 1. Multi-Way Script Transliteration & Phonetics
- **Latin / English (Phonetic)** $\longleftrightarrow$ **Kannada (ಕನ್ನಡ)**
- **Kannada (ಕನ್ನಡ)** $\longleftrightarrow$ **Tulu-Tigalari (Unicode 16.0)**
- **Latin / English** $\longleftrightarrow$ **Tulu-Tigalari (Unicode 16.0)**
- **Script Auto-Detection:** Intelligently detects input language/script (`detect_script`).
- **Tulu Language Phonetic Nuances:**
  - Handles the unique Tulu **"ae" sound** (represented in Kannada as `ೆ್`, e.g., `kODae` $\rightarrow$ `ಕೋಡೆ್` $\rightarrow$ `𑎒𑏆𑎞𑏁𑏎`).
  - Native Dravidian consonants: `ಳ` (`L`), `ಱ` (`rr` / `R`), `ೞ` (`zh`).
  - Ottakshara / geminates / conjunct stacking using Unicode 16.0 `U+113D0` (*TULU-TIGALARI CONJOINER*).
  - Standalone pure consonants using `U+113CE` (*TULU-TIGALARI SIGN VIRAMA*).
  - Measured character-mapping round-trip coverage on internal word lists (`1,000/1,000` words), external OCR/speech corpora, and assigned Unicode Kannada codepoints (`82/91 = 90.11%` mapped; rare archaic/Vedic signs unmapped).

### 2. Interactive Web Studio (Port 9000 & PWA Offline Support)
- **Multi-threaded Web Studio:** Serves by default on `http://localhost:9000/index.html` with dynamic port fallback and multi-threaded request handling.
- **Magic Slate (✍️ Interactive Handwriting Canvas):** Draw Tigalari and Kannada characters with mouse or touch. Real-time stroke recognition reconstructs unicode glyphs directly.
- **Vision Document OCR (📷):** Drag-and-drop or upload images containing Tulu/Kannada text for instant extraction and transliteration.
- **Text-to-Speech (🔊 TTS Audio Engine):** Local speech synthesis with Web Audio acoustic formant modeling and macOS native speech engine fallback.
- **Speech-to-Text Studio (🎙️ Whisper ASR):** Record voice or upload audio files to transcribe spoken Tulu into Kannada, Tigalari, Latin, and English.
- **Font-Independent Vector Card Exporter (✨ SVG & 📷 PNG):** Download publication-ready, scalable SVG cards or 2x retina PNG graphics that display Tigalari script perfectly on any device, even without the font installed.
- **PWA Mobile App:** Includes Service Worker (`sw.js`) and Web Manifest (`manifest.json`) for offline browser installation on Android, iOS, and macOS.

### 3. Grammar Translation & Dual-Engine Router
- **Deterministic FSM Grammar Rules:** Sub-millisecond (`< 0.1ms`) SOV $\longleftrightarrow$ SVO bidirectional sentence translation.
- **Neural SLM Hybrid Engine:** Dynamic router toggle between deterministic rules and contextual local Small Language Models (e.g., Qwen2.5 / Llama 3 via Ollama).
- **Tulu ➔ Kannada Romanized MT:** End-to-end Romanized pipeline translating Tulu to Kannada (e.g. `yaan illag barpe` $\rightarrow$ `naanu manege baruttEne.`).
- **Kannada (Romanized) ➔ English MT:** Experimental phrase-cache, suffix lookup, and compact Seq2Seq translation pipeline for Romanized Kannada-English pairs.

### 4. Canonical ASCII Romanization & Tokenization
- **Canonical Romanization Scheme (`romanization_scheme.py`):** Single source of truth covering all Tulu and Kannada phonemes (retroflexes `T, D, N, L`, aspirates `kh, gh, th, dh, ph, bh`, Tulu open-e `ae`, long vowels `aa, ee, oo, ii, uu`, and geminates).
- **Pure-ASCII Tokenizer (`tulu_tokenizer_tool.py`):** Patches tokenizers with canonical ASCII romanized phonemes—guaranteeing zero Indic or Tigalari codepoints in the vocabulary, completely avoiding token explosion.
- **Multi-Language TTS Engine (`tulu_tts_engine.py`):** Rule-based formant acoustic synthesis extending across 3 phoneme language profiles (Tulu, Kannada, English) with zero heavy model downloads.

### 4. Agglutinative Morphology & Lexicons
- **Lemmatization:** Deconstruct inflected words to recover canonical dictionary base lemmas (e.g. `ಇಲ್ಲಡ್` $\rightarrow$ `ಇಲ್ಲ`, `ಕುಡ್ಲಗ್` $\rightarrow$ `ಕುಡ್ಲ`, `ಬರ್ಪೆ` $\rightarrow$ `ಬಲೆ`).
- **8-Case Noun Declension Engine:** Full Dravidian case inflection (Nominative, Accusative, Dative, Genitive, Locative, Ablative, Instrumental, Sociative).
- **Verb Conjugation:** Tense $\times$ Person $\times$ Number $\times$ Polarity paradigms, negative forms (`-ಿಜಿ`), obligatives (`-ೊಡು`), infinitives (`-ಯೆರೆ`).
- **Basel Mission Historical Lexicon (1886):** Rev. August Männer's landmark dictionary with 204 cultural terms across 17 traditional agrarian and spiritual domains.

### 5. Zero-Burden LLM Preparation Suite
- **Stream Dataset Builder (`tulu_dataset_builder.py`):** Converts the master corpus into standard instruction tuning formats (`ShareGPT` / `Alpaca`) in `< 0.05s` with `O(1)` memory usage (`< 25MB` RAM).
- **Unicode 16.0 Tokenizer Tool (`tulu_tokenizer_tool.py`):** Patches Hugging Face tokenizers with official Tigalari codepoints (`U+11380`–`U+113FF`) and special Tulu ligatures (`ೆ್`, `ಱ`, `ೞ`) to prevent token fragmentation.
- **Micro-Batch LoRA Trainer (`tulu_llm_trainer.py`):** Hardware-safe trainer featuring an instant `--dry-run` simulation mode (<2s runtime, zero GPU load).
- **Ollama Modelfile Exporter (`Modelfile.tulu`):** Zero-training configuration to run ultra-lightweight models (like `qwen2.5:0.5b`, consuming < 400MB RAM) with prompt-engineered Tulu translation and Tigalari generation.

---

## 📁 Directory Structure

```
.
├── kannada_tigalari_converter/             # Layered Python Engine, NLP & ASR Suite
│   ├── __init__.py                         # Lazy PEP 562 package exports (~4 ms import)
│   ├── core/                               # Pure-stdlib Script Conversion, Codec & Paths
│   │   ├── paths.py                        # Canonical ROOT/DATASETS/SUBSETS/MODELS/WEB registry
│   │   ├── kannada_tigalari.py             # Kannada <-> Unicode 16.0 Tigalari (+ KTSA 113CB/F0-FB)
│   │   ├── tulu_phonetic.py                # Phonetic Latin <-> Kannada / Tigalari mapper
│   │   ├── custom_script.py                # Custom PUA script compatibility helper
│   │   ├── tulu_phonetic_codec.py          # Standalone 1-byte Discrete Phonetic Codec (256 IDs)
│   │   ├── transliterator.py               # Unified script detector & transliterator
│   │   └── observability.py                # Structured telemetry and metrics tracker
│   ├── lexicon/                            # Lexicons, Romanization & Dictionaries
│   │   ├── tulu_dictionary.py              # Modern Tulu dictionary & phonetic lookup
│   │   ├── historical_dictionary.py        # 1886 Basel Mission historical dictionary
│   │   ├── romanization_scheme.py          # Canonical ASCII Romanization helpers
│   │   ├── words_dataset_250.py            # 250-word canonical subset
│   │   ├── words_dataset_1000.py           # 1,000-word benchmark corpus
│   │   └── export_datasets_to_csv.py       # Export built-in lexicons to datasets/subsets/
│   ├── nlp/                                # Natural Language Processing, NMT & LLM Suite
│   │   ├── sentence_translator.py          # SOV <-> SVO grammar translation engine
│   │   ├── neural_translator.py            # Hybrid dual-engine router (Rule vs SLM)
│   │   ├── kn_en_translator.py             # Romanized Kannada -> English translator
│   │   ├── tulu_nmt_pipeline.py            # FLORES-200 Tulu-NMT benchmark & corpus pipeline
│   │   ├── tulu_morphology.py              # Morphological analyzer, POS tagger, declensions
│   │   ├── tulu_dataset_builder.py         # Memory-efficient stream dataset builder
│   │   ├── dataset_quality_segregator.py   # Streaming O(1) web corpus quality filter
│   │   ├── tulu_tokenizer_tool.py          # Tigalari Unicode 16.0 tokenizer patcher
│   │   ├── tulu_llm_trainer.py             # Micro-batch LoRA trainer with --dry-run
│   │   └── ollama_model_exporter.py        # Modelfile exporter for local SLMs
│   ├── scrapers/                           # Web & Digital Library Ingestion
│   │   ├── aatana_library_collector.py     # AATA 210-book digital library collector & OCR
│   │   ├── aatana_books_catalog.json       # Bundled AATA digital library catalog
│   │   ├── continuous_scraper.py           # Autonomous continuous harvester (101k+ SSOT)
│   │   ├── data_cleaner.py                 # Deduplication, sanitization & quality scoring
│   │   └── tulu_web_scraper.py             # Wikipedia & Wiktionary corpus scraper
│   ├── vision/                             # OCR & Handwriting Recognition
│   │   ├── stroke_recognizer.py            # Magic Slate geometric stroke recognizer
│   │   └── tulu_ocr_service.py             # Document preprocessing & Kannada/Tigalari OCR
│   ├── asr/                                # Speech Processing, Whisper LoRA & Phonetic CTC
│   │   ├── tulu_audio_pipeline.py          # 16kHz audio loader, VAD trimming, Mel-spectrogram
│   │   ├── tulu_asr_engine.py              # Whisper-tiny LoRA & Discrete Phonetic CTC router
│   │   ├── tulu_asr_trainer.py             # Whisper-LoRA MPS/CPU trainer & checkpoint exporter
│   │   ├── tulu_phonetic_asr.py            # 256-class Discrete Phonetic CTC acoustic model
│   │   └── tulu_tts_engine.py              # Local acoustic formant speech synthesizer
│   ├── benchmark.py                        # Automated performance & accuracy benchmark
│   ├── export_svg.py                       # Font-independent SVG vector card generator
│   └── cli.py                              # Unified CLI & Multi-threaded Web Server
├── web/                                    # Interactive Web Studio (PWA)
│   ├── index.html                          # Full-featured Web UI
│   ├── app.js                              # Client controller (Audio, Canvas, Transliterator)
│   ├── transliterator.js                   # Client-side Kannada/Tigalari/KTSA transliterator
│   ├── dictionary.js / historical_dict.js / aatana_books.js # Client lexicon data bundles
│   ├── style.css                           # Web Studio styling
│   ├── manifest.json                       # Progressive Web App manifest
│   ├── sw.js                               # Service Worker for offline asset caching
│   └── fonts/Mallige_Unicode_v2.ttf        # Embedded Unicode 16.0 Tigalari font
├── datasets/                               # Curated Datasets (Master Corpus, Lexicons, Audio)
│   ├── tulu_master_single_source_of_truth.csv # 209,155 non-dialogue entries (Tigalari + Kannada/Latin/English)
│   ├── tulu_master_consolidated_corpus.csv # 209,155 deduplicated non-dialogue entries (>2x 101,706 baseline)
│   └── subsets/                            # Domain-specific partitions, dialogue isolation & speech data
│       ├── tulu_movie_dialogues.csv        # 12,974 segregated cinema & stage-drama dialogue lines (disjoint)
│       ├── tulu_wikisource_books.csv       # 48,113 Tulu Wikisource proofread book sentences (non-drama)
│       ├── tulu_wikipedia_expanded.csv     # 24,969 Tulu Wikipedia dump sentences (non-drama)
│       ├── tulu_ia_academy_books.csv       # 24,921 Internet Archive Karnataka Tulu Sahitya Academy sentences
│       ├── tulu_hf_opus_parallel.csv       # 11,540 HuggingFace/OPUS/GitHub parallel & Tulu book entries
│       ├── real_speech_manifest.csv        # 1,302 authentic spoken Tulu recordings (1.80 hrs) with 1:1 ground truth
│       ├── real_speech_data/               # Standardized 16kHz mono audio (LanguagesHome, BoLI, Vaani, Commons)
│       ├── tulu_historical_gold_25k.csv    # 25,000 historical Tulu dictionary terms
│       └── tulu_lexicon_1000.csv           # 1,000 benchmark Tulu vocabulary entries
├── models/                                 # Trained Speech & Neural Model Checkpoints
│   ├── tulu_phonetic_ctc/                  # Discrete 256-class Phonetic CTC (`tulu_phonetic_asr.pt`)
│   ├── tulu_whisper_lora/                  # Whisper-tiny PEFT LoRA adapter & training summary
│   ├── kn_en_seq2seq/                      # Attention Seq2Seq KN-EN translator (`kn_en_seq2seq.pt`)
│   └── tulu_nmt/                           # Offline Bidirectional Tulu <-> English NMT (`tulu_nmt.pt`)
├── docs/                                   # In-Depth Guides, Unicode 16.0 Spec & Architecture
│   ├── TULU_MASTER_CORPUS_CREATION.md      # Detailed creation documentation for master corpus
│   └── U11380.pdf                          # Official Unicode 16.0 Tulu-Tigalari Standard
├── scripts/                                # Harvesters, corpus builders, and ASR trainers
│   ├── expand_tulu_corpus_2x.py            # 2x multi-source Internet harvester & dialogue segregator
│   ├── build_single_source_of_truth.py     # 209k+ SSOT & consolidated corpus builder
│   ├── build_historical_gold_25k.py        # Historical 25k corpus builder
│   ├── build_kn_en_corpus.py               # Kannada-English parallel corpus builder
│   ├── romanize_corpus.py                  # Canonical corpus Romanization utility
│   ├── harvest_boli_tulu_audio.py          # Harvester for BoLI Tulu Translation Showcase
│   ├── harvest_languageshome_tulu_audio.py # Harvester for LanguagesHome native recordings
│   ├── harvest_expanded_tulu_audio.py      # Harvester & 16kHz standardizer for Vaani + Wikimedia Commons audio
│   ├── push_to_huggingface.py              # Publisher for Hugging Face corpus & audio Hub repos
│   ├── train_and_verify_asr.py             # Whisper-LoRA training & verification runner
│   └── train_phonetic_asr.py               # Discrete Phonetic CTC ASR trainer
├── tests/                                  # Auto-discovered unit & regression tests (`run_tests.py`)
├── Modelfile.tulu                          # Zero-training Ollama Modelfile configuration
├── run_app.py                              # Launcher script for Web Studio (Port 9000)
└── run_tests.py                            # Discovers and runs software unit/regression tests
```

---

## ⚡ Quick Start

### 1. Launch the Web Studio (Port 9000)

Run from your terminal:
```bash
python3 run_app.py
```
Or:
```bash
python3 kannada_tigalari_converter/cli.py --web --port 9000
```
This automatically opens `http://localhost:9000/index.html` in your browser.

---

### 2. Python API Usage

```python
from kannada_tigalari_converter import transliterate, detect_script
from kannada_tigalari_converter.export_svg import TuluSvgExporter

# 1. Phonetic Latin -> Tulu-Tigalari (Unicode 16.0)
tig = transliterate("solmelu", from_script="latin", to_script="tigalari")
print(tig)  # 𑎱𑏆𑎭𑏐𑎪𑏁𑎭𑎻

# 2. Phonetic Latin -> Kannada
kan = transliterate("solmelu", from_script="latin", to_script="kannada")
print(kan)  # ಸೊಲ್ಮೆಲು

# 3. Tulu 'ae' sound
print(transliterate("kODae", from_script="latin", to_script="kannada"))   # ಕೋಡೆ್

# 4. Kannada -> Tulu-Tigalari
print(transliterate("ನಮಸ್ಕಾರ", from_script="kannada", to_script="tigalari"))  # 𑎥𑎪𑎱𑏐𑎒𑎸𑎬

# 5. Export font-independent SVG vector card
TuluSvgExporter.save_to_file("ನಮಸ್ಕಾರ", "namaskara.svg", theme="dark")
```

---

### 3. Command Line Interface (CLI)

```bash
# Convert English/Latin to Tigalari (default)
python3 kannada_tigalari_converter/cli.py "solmelu"

# Convert English/Latin to Kannada
python3 kannada_tigalari_converter/cli.py "solmelu" --to kannada

# Convert Kannada to Tigalari with Unicode codepoint breakdown
python3 kannada_tigalari_converter/cli.py "ನಮಸ್ಕಾರ" --debug

# Convert Tigalari back to Kannada
python3 kannada_tigalari_converter/cli.py "𑎥𑎪𑎱𑏐𑎒𑎸𑎬" --reverse

# Run zero-burden performance & accuracy benchmark
python3 kannada_tigalari_converter/cli.py --benchmark

# Morphological analysis of inflected Tulu words
python3 kannada_tigalari_converter/cli.py --analyze "ಇಲ್ಲಡ್"
python3 kannada_tigalari_converter/cli.py --lemmatize "ಬರ್ಪೆ"
python3 kannada_tigalari_converter/cli.py --decline "ಇಲ್ಲ"
python3 kannada_tigalari_converter/cli.py --conjugate "ಬಲೆ"
python3 kannada_tigalari_converter/cli.py --analyze-sentence "ಯಾನ್ ಇಲ್ಲಗ್ ಬರ್ಪೆ"

# Search 1886 Basel Mission Historical Tulu Dictionary
python3 kannada_tigalari_converter/cli.py --historical "agel"
```

---

### 4. Running the Benchmark Suite

To measure transliteration speed, sentence translation latency, and memory consumption locally:
```bash
python3 -m kannada_tigalari_converter.benchmark
```
*Results on Apple Silicon (M4):*
- **Transliteration Throughput:** `> 150,000 words/second` (measured round-trip coverage: `1,000/1,000` on curated lexicon; `82/91 = 90.11%` assigned Unicode Kannada codepoints; `89.26%` discrete-codec / `95.90%` Latin round-trip on `aatana_ocr_merged.csv`)
- **Sentence Translation Latency:** `~ 4.3 ms`
- **Morphology Parsing Speed:** `~ 4,000 parses/second`
- **Peak RAM Footprint:** `< 0.25 MB`
- **Total Duration:** `< 2.0 seconds`

---

### 5. Running with Local SLMs via Ollama

Run ultra-lightweight models (e.g. Qwen2.5-0.5B, consuming < 400MB RAM) without local GPU training:
```bash
# 1. Register the pre-configured Tulu Modelfile
ollama create tulu-slm -f Modelfile.tulu

# 2. Interact with the Tulu model
ollama run tulu-slm "Translate 'ಎಂಚ ಉಲ್ಲರ್' to English and Tigalari script"
```

---

### 6. Web Corpus Quality & Noise Segregation

Raw internet scraped data (Wikipedia, Wiktionary, OCR) contains artifacts such as wikitext leaks, incomplete table splits, and broken fragments. The quality segregation engine scores linguistic authenticity and partitions the data in `< 2.5s` using `O(1)` streaming:

```bash
# Segregate raw web data into high-quality and quarantined low-quality files
python3 kannada_tigalari_converter/cli.py --segregate-quality datasets/subsets/tulu_wikipedia_corpus.csv

# Encode / decode with the standalone 1-byte Custom Discrete Phonetic Codec
python3 kannada_tigalari_converter/cli.py --encode-custom "solmelu"
python3 kannada_tigalari_converter/cli.py --decode-custom tigalari "84 40 78 102 74 37 78 33"
```

*Results on Wikipedia Corpus (13,929 entries):*
- **⭐ High-Quality Dataset (`datasets/tulu_web_corpus_high_quality.csv`):** **11,522 records (82.7%)** (Grammatical, fluent Tulu with authentic morphology, ready for LLM fine-tuning).
- **⚠️ Low-Quality Quarantined (`datasets/tulu_web_corpus_low_quality.csv`):** **2,407 records (17.3%)** (Broken fragments, unbalanced brackets, wikitext `scope=` leaks, excessive table digits).

---

### 7. Authentic Spoken Tulu Speech Corpus & Whisper-LoRA ASR

This repository includes a curated authentic spoken Tulu audio collection of **1,302 native human recordings** (**1.80 hours**, 16kHz mono PCM `.wav`), paired 1:1 with ground-truth Kannada orthography, official Unicode 16.0 Tigalari script, canonical Roman transliteration, and source metadata:

| Collection Source | Spoken Clips | Audio Format | Ground-Truth Orthography |
| :--- | :---: | :---: | :---: |
| **Vaani Tulu (Dakshin Kannada)** | 965 | 16,000 Hz 16-bit Mono WAV | Kannada + Unicode 16.0 Tigalari + Roman |
| **BoLI Tulu Showcase (LIFE / Bhasha)** | 198 | 16,000 Hz 16-bit Mono WAV | Kannada + Unicode 16.0 Tigalari + Roman + English |
| **LanguagesHome Native Collection** | 91 | 16,000 Hz 16-bit Mono WAV | Kannada + Unicode 16.0 Tigalari + Roman + English |
| **Wikimedia Commons (Spell4Wiki & Lingua Libre)** | 48 | 16,000 Hz 16-bit Mono WAV | Kannada + Unicode 16.0 Tigalari + Roman |
| **Total Real Speech Dataset** | **1,302** | **16,000 Hz 16-bit Mono WAV** | **1.80 hrs Paired Multi-Script Audio** |

- **Zero-GPU / CPU-Friendly LoRA Training**:
  Because 99% of Whisper's weights remain frozen, fine-tuning only the small low-rank adapter matrices takes `< 500 MB RAM` and completes on Apple Silicon CPU/MPS without overheating your system:
  ```bash
  # Fine-tune Whisper-tiny LoRA adapter exclusively on all real human spoken Tulu recordings
  python3 -c "
  from kannada_tigalari_converter.asr.tulu_asr_trainer import TuluASRTrainer
  trainer = TuluASRTrainer()
  trainer.train(num_samples=0, epochs=3, use_real_speech=True, allow_synthetic_fallback=False)
  "
  # Transcribe with the lightweight Discrete 256-class Phonetic CTC backend
  python3 -m kannada_tigalari_converter.cli --transcribe datasets/subsets/real_speech_data/languageshome/langhome_009.wav --asr-backend phonetic

  # Train offline KN-EN Seq2Seq, bidirectional Tulu NMT, or extract all local AATA PDFs
  python3 -m kannada_tigalari_converter.cli --train-kn-en
  python3 -m kannada_tigalari_converter.cli --train-nmt
  python3 -m kannada_tigalari_converter.cli --ocr-all-local
  ```

---

### 8. Software Tests vs. Empirical Model Validation

Passing unit tests establishes **software and mapping correctness only** — it does **not** establish production ML accuracy. Model readiness requires held-out empirical evaluation plus native-speaker review:

* **Status (`Development Status :: 3 - Alpha`)**: Current ASR (`Whisper-tiny LoRA`: recorded `WER 0.48`, `CER 0.4649`; `Phonetic CTC`: `SER 51.2%`) and neural NMT (`Char-GRU NMT` on unseen FLORES-200) checkpoints are **experimental research baselines**, not production-grade systems.
* **Software Unit & ML/OCR Regression Tests** (code logic, deterministic round-trips, API contracts, split isolation, PyTorch Phonetic CTC/NMT checks, real-scan OCR, and external stroke tests; discovered dynamically):
  ```bash
  pip install -r requirements.txt -r requirements-ml.txt
  python3 run_tests.py --fail-on-skip
  ```
* **Held-Out Empirical Model Validation** (computes WER/CER, BLEU, chrF, 95% bootstrap confidence intervals across frozen held-out splits in `datasets/subsets/regression/`, measured script round-trip coverage, TTS WAV signal sanity, and native Tulu speaker evaluation status in `human_review_sheet.csv` & `tts_human_eval_sheet.csv`):
  ```bash
  python3 -m kannada_tigalari_converter.cli --validate-models
  ```

---

### 9. Documentation, Hugging Face Hub & Corpus Details

All curated datasets, movie dialogues, and standardized `16kHz` audio splits are synced across both GitHub and Hugging Face Hub:
- **Hugging Face Corpus Dataset:** [`JayanthaNayak/tulu-master-corpus`](https://huggingface.co/datasets/JayanthaNayak/tulu-master-corpus) (209,155 main corpus entries + 12,974 segregated `movie_dialogues` + subsets & NMT holdout splits)
- **Hugging Face Speech Audioset:** [`JayanthaNayak/tulu-speech-audioset`](https://huggingface.co/datasets/JayanthaNayak/tulu-speech-audioset) (1,302 manifest clips / 1,170 train + 130 held-out test Parquet Audio shards, 1.80 hours)

For details on how `tulu_master_consolidated_corpus.csv` was aggregated, deduplicated, and normalized across sources:
👉 Read [`docs/TULU_MASTER_CORPUS_CREATION.md`](file:///Users/jayanthanayak/Side_task/Tulu_Model/docs/TULU_MASTER_CORPUS_CREATION.md).

---

## 📜 License & Acknowledgements

- **License:** MIT License. See [LICENSE](LICENSE) for details.
- **Tigalari Unicode Font:** Embedded `Mallige Unicode v2` font supporting official Unicode 16.0 Tigalari codepoints.
- **Reference & Inspiration:** [AATA Transliterator (aatana.org)](https://aatana.org/transliterate/) and Rev. August Männer's 1886 Basel Mission Tulu Dictionary.
