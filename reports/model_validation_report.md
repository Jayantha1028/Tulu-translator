# Tulu Model Validation & Regression Report

- **Generated At**: `2026-12-09T20:05:36Z`
- **Model Maturity Verdict**: `EXPERIMENTAL_ALPHA` (experimental research models — NOT production-ready until external held-out datasets and human review meet target thresholds)
- **Bootstrap Resamples**: `1000` (`95% CI`, fixed seed `42`)

## 1. Software Tests vs. Empirical Model Validation
| Verification Layer | What It Checks | Pass Meaning |
| :--- | :--- | :--- |
| **Software Unit Tests** (`python3 run_tests.py`) | Script conversion round-trips, codec bijection, API contracts, split isolation | Deterministic code behavior works; does **not** prove general ML accuracy |
| **Empirical Model Validation** (`--validate-models`) | Held-out WER/CER, BLEU/chrF, 95% CIs, human linguistic review | Measures actual generalization on unseen audio & parallel text |

## 2. Speech Recognition (ASR) — Held-Out Regression (`seed=42`, `val_split=0.1`)
- Held-out audio samples: `29`
- **`whisper_tiny_lora`**: WER = `0.76` (95% CI `[0.6436, 0.8734]`), CER = `0.2871` (95% CI `[0.2402, 0.3328]`)
- **`phonetic_ctc_256`**: WER = `0.9` (95% CI `[0.8222, 0.9796]`), CER = `0.4472` (95% CI `[0.3873, 0.5022]`)
- Recorded Whisper training summary metric (`training_summary.json`): WER = `0.48`, CER = `0.4649`

## 3. Neural Machine Translation (NMT) — Held-Out & Unseen FLORES Regression
### Split: `independent_test` (`n = 232`)
- **Rule FSM Baseline**: `tcy->en` BLEU `55.3277` `[50.1621, 60.5803]`, chrF `86.8909` `[84.1367, 89.3612]` | `en->tcy` BLEU `0.05` `[0.0292, 0.0822]`, chrF `25.5022` `[21.736, 29.3844]`
- **Char-GRU Neural NMT**: `tcy->en` BLEU `0.2541` `[0.0258, 0.6781]`, chrF `6.2307` `[5.0466, 7.5439]` | `en->tcy` BLEU `0.0092` `[0.0075, 0.0111]`, chrF `8.9276` `[8.2553, 9.6661]`
### Split: `flores_unseen` (`n = 10`)
- **Rule FSM Baseline**: `tcy->en` BLEU `20.029` `[0.028, 50.009]`, chrF `36.967` `[17.004, 59.691]` | `en->tcy` BLEU `0.171` `[0.014, 0.385]`, chrF `30.655` `[13.658, 50.724]`
- **Char-GRU Neural NMT**: `tcy->en` BLEU `0.002` `[0.0, 0.005]`, chrF `3.783` `[1.525, 6.212]` | `en->tcy` BLEU `0.002` `[0.0, 0.005]`, chrF `6.565` `[4.356, 9.169]`

## 4. Kannada-Romanized -> English Holdout (`n = 103`)
- **Hybrid KN->EN**: BLEU `46.1904` `[37.2419, 55.0689]`, chrF `95.5397` `[91.6872, 98.5773]`
- **Neural Seq2Seq Only**: BLEU `0.5134` `[0.2503, 0.7817]`, chrF `20.2864` `[16.2481, 24.9068]`

## 5. Human Linguistic Review Status
- **Worksheet**: `datasets/subsets/regression/human_review_sheet.csv`
- **Status**: `PENDING_NATIVE_SPEAKER_REVIEW` (`0` reviewed / `55` items, `55` pending)
- Ratings columns (`adequacy_1_to_5`, `fluency_1_to_5`, `script_accuracy_1_to_5`) remain blank until scored by native Tulu reviewers.
