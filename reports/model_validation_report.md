# Tulu Model Validation & Regression Report

- **Generated At**: `2026-12-14T07:39:49Z`
- **Model Maturity Verdict**: `EXPERIMENTAL_ALPHA` (experimental research models — NOT production-ready until external held-out datasets and human review meet target thresholds)
- **Bootstrap Resamples**: `1000` (`95% CI`, fixed seed `42`)

## 1. Software Tests vs. Empirical Model Validation
| Verification Layer | What It Checks | Pass Meaning |
| :--- | :--- | :--- |
| **Software Unit Tests** (`python3 run_tests.py`) | Script conversion round-trips, codec bijection, API contracts, split isolation | Deterministic code behavior works; does **not** prove general ML accuracy |
| **Empirical Model Validation** (`--validate-models`) | Held-out WER/CER, BLEU/chrF, 95% CIs, human linguistic review | Measures actual generalization on unseen audio & parallel text |

## 2. Speech Recognition (ASR) — Held-Out Regression (`seed=42`, `val_split=0.1`)
- Held-out audio samples: `0`

## 3. Neural Machine Translation (NMT) — Held-Out & Unseen FLORES Regression
### Split: `independent_test` (`n = 1309`)
- **Rule FSM Baseline**: `tcy->en` BLEU `0.5784` `[0.3448, 0.859]`, chrF `15.6142` `[14.3802, 16.9343]` | `en->tcy` BLEU `0.0215` `[0.0189, 0.0245]`, chrF `19.1661` `[18.2114, 20.1629]`
- **Char-GRU Neural NMT**: `tcy->en` BLEU `2.8978` `[2.3527, 3.5305]`, chrF `22.8114` `[21.996, 23.6414]` | `en->tcy` BLEU `0.1135` `[0.0774, 0.1587]`, chrF `23.8058` `[22.9223, 24.7088]`
### Split: `flores_unseen` (`n = 10`)
- **Rule FSM Baseline**: `tcy->en` BLEU `20.029` `[0.028, 50.009]`, chrF `36.967` `[17.004, 59.691]` | `en->tcy` BLEU `0.171` `[0.014, 0.385]`, chrF `30.655` `[13.658, 50.724]`
- **Char-GRU Neural NMT**: `tcy->en` BLEU `0.076` `[0.015, 0.176]`, chrF `18.983` `[11.741, 27.149]` | `en->tcy` BLEU `0.093` `[0.021, 0.21]`, chrF `18.742` `[9.547, 30.028]`

## 4. Kannada-Romanized -> English Holdout (`n = 103`)
- **Hybrid KN->EN**: BLEU `46.1904` `[37.2419, 55.0689]`, chrF `95.5397` `[91.6872, 98.5773]`
- **Neural Seq2Seq Only**: BLEU `0.5134` `[0.2503, 0.7817]`, chrF `20.2864` `[16.2481, 24.9068]`

## 5. Text-to-Speech (TTS) — Acoustic Signal Sanity & Native-Speaker Protocol
- **Scope Note**: Automated WAV checks measure format, amplitude, modulation, and spectral spread only; native Tulu speaker MOS/intelligibility/phoneme listening review is required before quality claims.
- **Backend `system_tts`**: valid WAVs `6/6`, mean duration `1.292s`, mean RMS `0.1478`, envelope modulation std `0.0829`, spectral centroid spread `410.4 Hz`
- **Backend `acoustic_formants`**: valid WAVs `6/6`, mean duration `0.842s`, mean RMS `0.1626`, envelope modulation std `0.0739`, spectral centroid spread `1556.0 Hz`
- **Native Speaker Listening Sheet**: `datasets/subsets/regression/tts_human_eval_sheet.csv` -> `PENDING_NATIVE_SPEAKER_LISTENING_TEST` (`0` reviewed / `12` prompts)

## 6. Measured Script Round-Trip Coverage
- **Assigned Kannada Block (`U+0C80`–`U+0CFF`)**: `82/91` (`90.11%`; unmapped archaic/Vedic signs: `9`)
- **Internal 1,000-Word Lexicon**: KN<->Tig `1000/1000` (`100.00%`), Codec `1000/1000` (`100.00%`), Latin `1000/1000` (`100.00%`)
- **External AATA OCR Corpus (`n = 3931`)**: KN<->Tig `3931/3931` (`100.00%`), Codec `3509/3931` (`89.26%`), Latin `3770/3931` (`95.90%`)
- **External Speech Manifest (`n = 1323`)**: KN<->Tig `1323/1323` (`100.00%`), Codec `1323/1323` (`100.00%`), Latin `1308/1323` (`98.87%`)

## 7. Human Linguistic Review Status (ASR & NMT)
- **Worksheet**: `datasets/subsets/regression/human_review_sheet.csv`
- **Status**: `PENDING_NATIVE_SPEAKER_REVIEW` (`0` reviewed / `25` items, `25` pending)
- Ratings columns (`adequacy_1_to_5`, `fluency_1_to_5`, `script_accuracy_1_to_5`) remain blank until scored by native Tulu reviewers.
