"""
Empirical Held-Out Model Validation & Regression Suite
=====================================================
Explicitly separates deterministic unit tests (software correctness) from empirical
model validation (ASR WER/CER, NMT BLEU/chrF, 95% bootstrap confidence intervals,
and native-speaker human review status).
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .core.paths import MODELS_DIR, ROOT_DIR, SUBSETS_DIR, resolve_dataset_path

REGRESSION_DIR = os.path.join(SUBSETS_DIR, "regression")
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")


def edit_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Exact Levenshtein edit distance between two sequences."""
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalize_eval_text(text: str) -> str:
    """Lowercase and strip punctuation/extra spaces for fair WER/CER comparison."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return " ".join(cleaned.split())


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute sample mean and percentile 95% bootstrap CI with fixed RNG seed."""
    n = len(values)
    if n == 0:
        return {"mean": None, "ci_95_low": None, "ci_95_high": None, "n": 0, "n_boot": n_boot}

    mean_val = sum(values) / n
    if n == 1:
        v = round(float(mean_val), 4)
        return {"mean": v, "ci_95_low": v, "ci_95_high": v, "n": 1, "n_boot": n_boot}

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n))
        boot_means.append(s / n)
    boot_means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (n_boot - 1))))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1))))
    return {
        "mean": round(float(mean_val), 4),
        "ci_95_low": round(float(boot_means[lo_idx]), 4),
        "ci_95_high": round(float(boot_means[hi_idx]), 4),
        "n": n,
        "n_boot": n_boot,
    }


def bootstrap_ratio_ci(
    numerators: Sequence[int],
    denominators: Sequence[int],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute corpus micro error rate sum(num)/sum(den) and paired bootstrap 95% CI."""
    n = min(len(numerators), len(denominators))
    if n == 0 or sum(denominators[:n]) == 0:
        return {"rate": None, "ci_95_low": None, "ci_95_high": None, "edits": 0, "ref_units": 0, "n": n, "n_boot": n_boot}

    tot_num = sum(numerators[:n])
    tot_den = sum(denominators[:n])
    rate = tot_num / max(1, tot_den)

    if n == 1:
        r = round(float(rate), 4)
        return {
            "rate": r, "ci_95_low": r, "ci_95_high": r,
            "edits": tot_num, "ref_units": tot_den, "n": 1, "n_boot": n_boot,
        }

    rng = random.Random(seed)
    boot_rates: List[float] = []
    for _ in range(n_boot):
        b_num = 0
        b_den = 0
        for _ in range(n):
            idx = rng.randrange(n)
            b_num += numerators[idx]
            b_den += denominators[idx]
        boot_rates.append(b_num / max(1, b_den))
    boot_rates.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (n_boot - 1))))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1))))
    return {
        "rate": round(float(rate), 4),
        "ci_95_low": round(float(boot_rates[lo_idx]), 4),
        "ci_95_high": round(float(boot_rates[hi_idx]), 4),
        "edits": int(tot_num),
        "ref_units": int(tot_den),
        "n": n,
        "n_boot": n_boot,
    }


def compute_wer_cer_stats(
    references: Sequence[str],
    hypotheses: Sequence[str],
    normalize_fn: Callable[[str], str] = normalize_eval_text,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute corpus WER and CER with paired utterance-level 95% bootstrap CIs."""
    word_edits: List[int] = []
    word_lens: List[int] = []
    char_edits: List[int] = []
    char_lens: List[int] = []
    per_sample: List[Dict[str, Any]] = []

    for ref_raw, hyp_raw in zip(references, hypotheses):
        ref_n = normalize_fn(ref_raw)
        hyp_n = normalize_fn(hyp_raw)
        ref_w = ref_n.split()
        hyp_w = hyp_n.split()
        w_ed = edit_distance(ref_w, hyp_w)
        c_ed = edit_distance(list(ref_n), list(hyp_n))
        w_den = max(1, len(ref_w))
        c_den = max(1, len(ref_n))

        word_edits.append(w_ed)
        word_lens.append(w_den)
        char_edits.append(c_ed)
        char_lens.append(c_den)
        per_sample.append({
            "wer": round(w_ed / w_den, 4),
            "cer": round(c_ed / c_den, 4),
        })

    return {
        "wer": bootstrap_ratio_ci(word_edits, word_lens, seed=seed),
        "cer": bootstrap_ratio_ci(char_edits, char_lens, seed=seed),
        "per_sample": per_sample,
    }


def build_regression_sets(force: bool = False, seed: int = 42) -> Dict[str, str]:
    """
    Create frozen held-out regression CSVs cleanly isolated from training splits:
      1. `asr_holdout_regression.csv`: exact val_split=0.1 holdout from real_speech_manifest
      2. `nmt_holdout_regression.csv`: independent source-deduplicated test split + unseen FLORES
      3. `kn_en_holdout_regression.csv`: exact 10% holdout from kn_en_parallel_romanized
    """
    os.makedirs(REGRESSION_DIR, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. ASR Holdout Regression Set (matching TuluPhoneticASRTrainer & TuluASRTrainer split)
    asr_path = os.path.join(REGRESSION_DIR, "asr_holdout_regression.csv")
    if force or not os.path.isfile(asr_path):
        manifest_path = resolve_dataset_path("real_speech_manifest.csv", prefer_subsets=True)
        eligible: List[Dict[str, str]] = []
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    raw_audio = row.get("audio_path", "")
                    full_audio = raw_audio if os.path.isabs(raw_audio) else os.path.join(ROOT_DIR, raw_audio)
                    dur = float(row.get("duration_sec", 0.0) or 0.0)
                    if os.path.isfile(full_audio) and dur >= 0.3:
                        eligible.append(row)
        rng = random.Random(seed)
        shuffled = list(eligible)
        rng.shuffle(shuffled)
        val_start = max(1, int(len(shuffled) * 0.9))
        holdout_rows = shuffled[val_start:] if eligible else []
        fieldnames = [
            "sample_id", "audio_path", "duration_sec",
            "tulu_kannada", "tulu_tigalari", "tulu_latin", "english_translation", "source",
        ]
        with open(asr_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in holdout_rows:
                writer.writerow({
                    "sample_id": r.get("audio_id", ""),
                    "audio_path": r.get("audio_path", ""),
                    "duration_sec": r.get("duration_sec", ""),
                    "tulu_kannada": r.get("tulu_kannada", ""),
                    "tulu_tigalari": r.get("tulu_tigalari", ""),
                    "tulu_latin": r.get("tulu_latin", ""),
                    "english_translation": r.get("english_translation", ""),
                    "source": r.get("source", ""),
                })
    paths["asr_holdout"] = asr_path

    # 2. NMT Holdout Regression Set (independent split + unseen FLORES benchmark)
    nmt_path = os.path.join(REGRESSION_DIR, "nmt_holdout_regression.csv")
    if force or not os.path.isfile(nmt_path):
        from .core.tulu_phonetic import latin_to_kannada
        from .lexicon.romanization_scheme import to_canonical_roman
        from .nlp.tulu_nmt_pipeline import FLORES_TULU_BENCHMARK_SAMPLES, TuluNMTTrainer

        splits = TuluNMTTrainer.create_splits(max_ssot_samples=1500, seed=seed)
        fieldnames = ["sample_id", "split_name", "tcy_kannada", "tcy_romanized", "eng_reference"]
        with open(nmt_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for idx, rec in enumerate(splits["test_records"], start=1):
                writer.writerow({
                    "sample_id": f"nmt_test_{idx:04d}",
                    "split_name": "independent_test",
                    "tcy_kannada": latin_to_kannada(rec["tcy_rom"]),
                    "tcy_romanized": rec["tcy_rom"],
                    "eng_reference": rec["eng"],
                })
            for idx, item in enumerate(FLORES_TULU_BENCHMARK_SAMPLES, start=1):
                writer.writerow({
                    "sample_id": f"flores_{idx:02d}",
                    "split_name": "flores_unseen",
                    "tcy_kannada": item["tcy_Knda"],
                    "tcy_romanized": to_canonical_roman(item["tcy_Knda"]).strip(),
                    "eng_reference": item["eng_Latn"],
                })
    paths["nmt_holdout"] = nmt_path

    # 3. KN-EN Holdout Regression Set (exact 10% holdout from train_kn_en_seq2seq, seed=42)
    kn_en_path = os.path.join(REGRESSION_DIR, "kn_en_holdout_regression.csv")
    if force or not os.path.isfile(kn_en_path):
        src_csv = resolve_dataset_path("kn_en_parallel_romanized.csv", prefer_subsets=True)
        pairs: List[Tuple[str, str]] = []
        if os.path.isfile(src_csv):
            with open(src_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    src = (row.get("kannada_romanized") or "").strip().lower()
                    tgt = (row.get("english") or "").strip()
                    if src and tgt:
                        pairs.append((src, tgt))
        rng = random.Random(seed)
        rng.shuffle(pairs)
        split = max(1, int(len(pairs) * 0.9))
        holdout = pairs[split:] if pairs else []
        with open(kn_en_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_id", "kannada_romanized", "eng_reference"])
            writer.writeheader()
            for idx, (kn_r, en_r) in enumerate(holdout, start=1):
                writer.writerow({
                    "sample_id": f"kn_en_val_{idx:04d}",
                    "kannada_romanized": kn_r,
                    "eng_reference": en_r,
                })
    paths["kn_en_holdout"] = kn_en_path
    return paths


def _evaluate_nmt_regression(nmt_csv: str, seed: int = 42) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate offline TuluNMTInference and deterministic FSM baseline on held-out NMT splits."""
    from .nlp.sentence_translator import FullSentenceTranslator
    from .nlp.tulu_nmt_pipeline import NMTMetrics, TuluNMTInference

    rows_by_split: Dict[str, List[Dict[str, str]]] = {"independent_test": [], "flores_unseen": []}
    with open(nmt_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_split.setdefault(r["split_name"], []).append(r)

    nmt = TuluNMTInference()
    nmt_ready = nmt.is_available()
    results: Dict[str, Any] = {"nmt_checkpoint_loaded": nmt_ready, "splits": {}}
    review_rows: List[Dict[str, Any]] = []

    for split_name, rows in rows_by_split.items():
        if not rows:
            continue
        neural_t2e_bleu, neural_t2e_chrf = [], []
        neural_e2t_bleu, neural_e2t_chrf = [], []
        fsm_t2e_bleu, fsm_t2e_chrf = [], []
        fsm_e2t_bleu, fsm_e2t_chrf = [], []

        for idx, r in enumerate(rows):
            tcy_kn = r["tcy_kannada"]
            tcy_rom = r["tcy_romanized"]
            eng_ref = r["eng_reference"]

            # Rule FSM baseline
            fsm_t2e = FullSentenceTranslator.translate(tcy_kn, source_lang="tulu").translated_text
            fsm_e2t = FullSentenceTranslator.translate(eng_ref, source_lang="english").tulu_latin
            fsm_t2e_bleu.append(NMTMetrics.sentence_bleu(fsm_t2e, eng_ref))
            fsm_t2e_chrf.append(NMTMetrics.sentence_chrf(fsm_t2e, eng_ref))
            fsm_e2t_bleu.append(NMTMetrics.sentence_bleu(fsm_e2t, tcy_rom))
            fsm_e2t_chrf.append(NMTMetrics.sentence_chrf(fsm_e2t, tcy_rom))

            # Neural NMT checkpoint (if available)
            if nmt_ready:
                n_t2e = str(nmt.translate(tcy_rom, source_lang="tulu").get("translated_text", ""))
                n_e2t = str(nmt.translate(eng_ref, source_lang="english").get("tulu_latin", ""))
                b_t2e = NMTMetrics.sentence_bleu(n_t2e, eng_ref)
                c_t2e = NMTMetrics.sentence_chrf(n_t2e, eng_ref)
                b_e2t = NMTMetrics.sentence_bleu(n_e2t, tcy_rom)
                c_e2t = NMTMetrics.sentence_chrf(n_e2t, tcy_rom)
                neural_t2e_bleu.append(b_t2e)
                neural_t2e_chrf.append(c_t2e)
                neural_e2t_bleu.append(b_e2t)
                neural_e2t_chrf.append(c_e2t)
            else:
                n_t2e, b_t2e, c_t2e = "", 0.0, 0.0

            # Include all FLORES unseen samples + top 15 independent_test items in human review sheet
            if split_name == "flores_unseen" or idx < 15:
                review_rows.append({
                    "model_id": "tulu_nmt_seq2seq" if nmt_ready else "rule_fsm",
                    "domain": "translation_tcy2en",
                    "split_name": split_name,
                    "sample_id": r["sample_id"],
                    "source_text": f"{tcy_kn} ({tcy_rom})",
                    "reference_text": eng_ref,
                    "hypothesis_text": n_t2e if nmt_ready else fsm_t2e,
                    "primary_metric": f"BLEU={b_t2e:.2f}" if nmt_ready else f"BLEU={fsm_t2e_bleu[-1]:.2f}",
                    "secondary_metric": f"chrF={c_t2e:.2f}" if nmt_ready else f"chrF={fsm_t2e_chrf[-1]:.2f}",
                })

        split_entry: Dict[str, Any] = {
            "num_samples": len(rows),
            "rule_fsm_baseline": {
                "tcy2en_bleu": bootstrap_mean_ci(fsm_t2e_bleu, seed=seed),
                "tcy2en_chrf": bootstrap_mean_ci(fsm_t2e_chrf, seed=seed),
                "en2tcy_bleu": bootstrap_mean_ci(fsm_e2t_bleu, seed=seed),
                "en2tcy_chrf": bootstrap_mean_ci(fsm_e2t_chrf, seed=seed),
            },
        }
        if nmt_ready:
            split_entry["neural_nmt_seq2seq"] = {
                "tcy2en_bleu": bootstrap_mean_ci(neural_t2e_bleu, seed=seed),
                "tcy2en_chrf": bootstrap_mean_ci(neural_t2e_chrf, seed=seed),
                "en2tcy_bleu": bootstrap_mean_ci(neural_e2t_bleu, seed=seed),
                "en2tcy_chrf": bootstrap_mean_ci(neural_e2t_chrf, seed=seed),
            }
        results["splits"][split_name] = split_entry

    return results, review_rows


def _evaluate_kn_en_regression(kn_en_csv: str, seed: int = 42) -> Dict[str, Any]:
    """Evaluate KN->EN hybrid translator and pure neural Seq2Seq on held-out pairs."""
    from .nlp.kn_en_translator import KannadaEnglishTranslator
    from .nlp.tulu_nmt_pipeline import NMTMetrics

    rows: List[Dict[str, str]] = []
    with open(kn_en_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"num_samples": 0}

    tr = KannadaEnglishTranslator()
    hybrid_bleu, hybrid_chrf = [], []
    neural_bleu, neural_chrf = [], []
    neural_loaded = tr._ensure_neural_model()

    for r in rows:
        src = r["kannada_romanized"]
        ref = r["eng_reference"]
        hyp_h = tr.translate(src)
        hybrid_bleu.append(NMTMetrics.sentence_bleu(hyp_h, ref))
        hybrid_chrf.append(NMTMetrics.sentence_chrf(hyp_h, ref))
        if neural_loaded:
            hyp_n, _ = tr.translate_neural(src)
            neural_bleu.append(NMTMetrics.sentence_bleu(hyp_n, ref))
            neural_chrf.append(NMTMetrics.sentence_chrf(hyp_n, ref))

    out: Dict[str, Any] = {
        "num_samples": len(rows),
        "neural_checkpoint_loaded": neural_loaded,
        "hybrid_translator": {
            "bleu": bootstrap_mean_ci(hybrid_bleu, seed=seed),
            "chrf": bootstrap_mean_ci(hybrid_chrf, seed=seed),
        },
    }
    if neural_loaded:
        out["neural_seq2seq_only"] = {
            "bleu": bootstrap_mean_ci(neural_bleu, seed=seed),
            "chrf": bootstrap_mean_ci(neural_chrf, seed=seed),
        }
    return out


def _evaluate_asr_regression(
    asr_csv: str,
    run_whisper: bool = True,
    run_phonetic: bool = True,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate Whisper-LoRA and Phonetic CTC ASR on the held-out audio regression set."""
    from .lexicon.romanization_scheme import to_canonical_roman

    rows = list(csv.DictReader(open(asr_csv, "r", encoding="utf-8")))
    summary: Dict[str, Any] = {"num_samples": len(rows), "models": {}}
    review_rows: List[Dict[str, Any]] = []

    whisper_summary_path = os.path.join(MODELS_DIR, "tulu_whisper_lora", "training_summary.json")
    if os.path.isfile(whisper_summary_path):
        try:
            with open(whisper_summary_path, "r", encoding="utf-8") as f:
                ws = json.load(f)
            summary["recorded_whisper_training_eval"] = ws.get("history", {}).get("eval_metrics", {})
        except Exception:
            pass

    if not rows:
        return summary, review_rows

    ref_latins = [r["tulu_latin"] for r in rows]
    ref_kannadas = [r["tulu_kannada"] for r in rows]

    # 1. Whisper-LoRA Held-Out Evaluation
    if run_whisper:
        try:
            from .asr.tulu_asr_engine import TuluSpeechRecognizer
            whisper_rec = TuluSpeechRecognizer(asr_backend="whisper")
            if whisper_rec.model is not None:
                hyps_lat: List[str] = []
                for r in rows:
                    ap = r["audio_path"] if os.path.isabs(r["audio_path"]) else os.path.join(ROOT_DIR, r["audio_path"])
                    res = whisper_rec.transcribe(ap)
                    hyps_lat.append(res.latin or to_canonical_roman(res.kannada))
                stats = compute_wer_cer_stats(ref_latins, hyps_lat, seed=seed)
                summary["models"]["whisper_tiny_lora"] = {
                    "reference_script": "romanized_latin",
                    "wer": stats["wer"],
                    "cer": stats["cer"],
                }
                for r, hyp, sc in zip(rows[:15], hyps_lat[:15], stats["per_sample"][:15]):
                    review_rows.append({
                        "model_id": "whisper_tiny_lora",
                        "domain": "speech_asr",
                        "split_name": "asr_holdout",
                        "sample_id": r["sample_id"],
                        "source_text": r["audio_path"],
                        "reference_text": f"{r['tulu_kannada']} ({r['tulu_latin']})",
                        "hypothesis_text": hyp,
                        "primary_metric": f"WER={sc['wer']:.3f}",
                        "secondary_metric": f"CER={sc['cer']:.3f}",
                    })
        except Exception as err:
            summary["models"]["whisper_tiny_lora"] = {"error": str(err)}

    # 2. Discrete Phonetic CTC Held-Out Evaluation
    if run_phonetic:
        try:
            from .asr.tulu_phonetic_asr import TuluPhoneticASRInference
            phon_ckpt = os.path.join(MODELS_DIR, "tulu_phonetic_ctc", "tulu_phonetic_asr.pt")
            if os.path.isfile(phon_ckpt):
                phon = TuluPhoneticASRInference(model_path=phon_ckpt)
                hyps_kn: List[str] = []
                hyps_rom: List[str] = []
                for r in rows:
                    ap = r["audio_path"] if os.path.isabs(r["audio_path"]) else os.path.join(ROOT_DIR, r["audio_path"])
                    res = phon.transcribe(ap)
                    hyps_kn.append(res.get("kannada", ""))
                    hyps_rom.append(res.get("romanized", ""))
                stats_kn = compute_wer_cer_stats(ref_kannadas, hyps_kn, seed=seed)
                stats_rom = compute_wer_cer_stats(ref_latins, hyps_rom, seed=seed)
                summary["models"]["phonetic_ctc_256"] = {
                    "kannada_wer": stats_kn["wer"],
                    "kannada_cer": stats_kn["cer"],
                    "romanized_wer": stats_rom["wer"],
                    "romanized_cer": stats_rom["cer"],
                }
                for r, hyp, sc in zip(rows[:15], hyps_kn[:15], stats_rom["per_sample"][:15]):
                    review_rows.append({
                        "model_id": "phonetic_ctc_256",
                        "domain": "speech_asr",
                        "split_name": "asr_holdout",
                        "sample_id": r["sample_id"],
                        "source_text": r["audio_path"],
                        "reference_text": f"{r['tulu_kannada']} ({r['tulu_latin']})",
                        "hypothesis_text": hyp,
                        "primary_metric": f"WER={sc['wer']:.3f}",
                        "secondary_metric": f"CER={sc['cer']:.3f}",
                    })
        except Exception as err:
            summary["models"]["phonetic_ctc_256"] = {"error": str(err)}

    return summary, review_rows


def sync_human_review_sheet(review_rows: List[Dict[str, Any]], sheet_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Create or refresh `human_review_sheet.csv` while preserving any completed native-speaker
    reviews. Never fabricates ratings: unreviewed items stay explicitly `PENDING_HUMAN_REVIEW`.
    """
    target_path = sheet_path or os.path.join(REGRESSION_DIR, "human_review_sheet.csv")
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    fieldnames = [
        "model_id", "domain", "split_name", "sample_id", "source_text",
        "reference_text", "hypothesis_text", "primary_metric", "secondary_metric",
        "adequacy_1_to_5", "fluency_1_to_5", "script_accuracy_1_to_5",
        "reviewer_id", "review_status", "reviewer_notes",
    ]

    existing_reviews: Dict[Tuple[str, str], Dict[str, str]] = {}
    if os.path.isfile(target_path):
        with open(target_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                status = (row.get("review_status") or "").strip().upper()
                if status and status != "PENDING_HUMAN_REVIEW":
                    existing_reviews[(row["model_id"], row["sample_id"])] = row

    merged: List[Dict[str, str]] = []
    for row in review_rows:
        key = (row["model_id"], row["sample_id"])
        prev = existing_reviews.get(key)
        if prev:
            merged.append(prev)
        else:
            merged.append({
                **{k: str(row.get(k, "")) for k in fieldnames[:9]},
                "adequacy_1_to_5": "",
                "fluency_1_to_5": "",
                "script_accuracy_1_to_5": "",
                "reviewer_id": "",
                "review_status": "PENDING_HUMAN_REVIEW",
                "reviewer_notes": "",
            })

    with open(target_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged)

    reviewed = [r for r in merged if r["review_status"] != "PENDING_HUMAN_REVIEW"]
    adequacy_vals = [float(r["adequacy_1_to_5"]) for r in reviewed if r.get("adequacy_1_to_5")]
    fluency_vals = [float(r["fluency_1_to_5"]) for r in reviewed if r.get("fluency_1_to_5")]
    script_vals = [float(r["script_accuracy_1_to_5"]) for r in reviewed if r.get("script_accuracy_1_to_5")]

    return {
        "sheet_path": os.path.relpath(target_path, ROOT_DIR),
        "total_items": len(merged),
        "reviewed_count": len(reviewed),
        "pending_count": len(merged) - len(reviewed),
        "status": "HUMAN_REVIEW_COMPLETE" if merged and len(reviewed) == len(merged) else "PENDING_NATIVE_SPEAKER_REVIEW",
        "mean_adequacy_1_to_5": round(sum(adequacy_vals) / len(adequacy_vals), 2) if adequacy_vals else None,
        "mean_fluency_1_to_5": round(sum(fluency_vals) / len(fluency_vals), 2) if fluency_vals else None,
        "mean_script_accuracy_1_to_5": round(sum(script_vals) / len(script_vals), 2) if script_vals else None,
    }


def _render_validation_markdown(report: Dict[str, Any]) -> str:
    """Format an honest, concise Markdown validation summary separating tests from ML evaluation."""
    lines = [
        "# Tulu Model Validation & Regression Report",
        "",
        f"- **Generated At**: `{report['generated_at']}`",
        f"- **Model Maturity Verdict**: `{report['readiness_verdict']}` (experimental research models — NOT production-ready until external held-out datasets and human review meet target thresholds)",
        f"- **Bootstrap Resamples**: `{report['bootstrap_resamples']}` (`95% CI`, fixed seed `{report['seed']}`)",
        "",
        "## 1. Software Tests vs. Empirical Model Validation",
        "| Verification Layer | What It Checks | Pass Meaning |",
        "| :--- | :--- | :--- |",
        "| **Software Unit Tests** (`python3 run_tests.py`) | Script conversion round-trips, codec bijection, API contracts, split isolation | Deterministic code behavior works; does **not** prove general ML accuracy |",
        "| **Empirical Model Validation** (`--validate-models`) | Held-out WER/CER, BLEU/chrF, 95% CIs, human linguistic review | Measures actual generalization on unseen audio & parallel text |",
        "",
        "## 2. Speech Recognition (ASR) — Held-Out Regression (`seed=42`, `val_split=0.1`)",
    ]

    asr = report.get("asr", {})
    lines.append(f"- Held-out audio samples: `{asr.get('num_samples', 0)}`")
    for name, m in asr.get("models", {}).items():
        if "error" in m:
            lines.append(f"- `{name}`: Error `{m['error']}`")
            continue
        wer = m.get("wer") or m.get("romanized_wer") or {}
        cer = m.get("cer") or m.get("romanized_cer") or {}
        lines.append(
            f"- **`{name}`**: WER = `{wer.get('rate')}` (95% CI `[{wer.get('ci_95_low')}, {wer.get('ci_95_high')}]`), "
            f"CER = `{cer.get('rate')}` (95% CI `[{cer.get('ci_95_low')}, {cer.get('ci_95_high')}]`)"
        )
    rec_w = asr.get("recorded_whisper_training_eval") or {}
    if rec_w:
        lines.append(
            f"- Recorded Whisper training summary metric (`training_summary.json`): WER = `{rec_w.get('wer')}`, CER = `{rec_w.get('cer')}`"
        )

    lines.extend(["", "## 3. Neural Machine Translation (NMT) — Held-Out & Unseen FLORES Regression"])
    nmt = report.get("nmt", {})
    for split_name, sp in nmt.get("splits", {}).items():
        lines.append(f"### Split: `{split_name}` (`n = {sp.get('num_samples', 0)}`)")
        for eng_name, label in (("rule_fsm_baseline", "Rule FSM Baseline"), ("neural_nmt_seq2seq", "Char-GRU Neural NMT")):
            block = sp.get(eng_name)
            if not block:
                continue
            tb, tc = block["tcy2en_bleu"], block["tcy2en_chrf"]
            eb, ec = block["en2tcy_bleu"], block["en2tcy_chrf"]
            lines.append(
                f"- **{label}**: "
                f"`tcy->en` BLEU `{tb['mean']}` `[{tb['ci_95_low']}, {tb['ci_95_high']}]`, "
                f"chrF `{tc['mean']}` `[{tc['ci_95_low']}, {tc['ci_95_high']}]` | "
                f"`en->tcy` BLEU `{eb['mean']}` `[{eb['ci_95_low']}, {eb['ci_95_high']}]`, "
                f"chrF `{ec['mean']}` `[{ec['ci_95_low']}, {ec['ci_95_high']}]`"
            )

    kn_en = report.get("kn_en", {})
    if kn_en.get("num_samples"):
        lines.extend(["", f"## 4. Kannada-Romanized -> English Holdout (`n = {kn_en['num_samples']}`)"])
        for key, label in (("hybrid_translator", "Hybrid KN->EN"), ("neural_seq2seq_only", "Neural Seq2Seq Only")):
            blk = kn_en.get(key)
            if blk:
                b, c = blk["bleu"], blk["chrf"]
                lines.append(
                    f"- **{label}**: BLEU `{b['mean']}` `[{b['ci_95_low']}, {b['ci_95_high']}]`, "
                    f"chrF `{c['mean']}` `[{c['ci_95_low']}, {c['ci_95_high']}]`"
                )

    hr = report.get("human_review", {})
    lines.extend([
        "",
        "## 5. Human Linguistic Review Status",
        f"- **Worksheet**: `{hr.get('sheet_path', '')}`",
        f"- **Status**: `{hr.get('status', 'PENDING_NATIVE_SPEAKER_REVIEW')}` (`{hr.get('reviewed_count', 0)}` reviewed / `{hr.get('total_items', 0)}` items, `{hr.get('pending_count', 0)}` pending)",
        "- Ratings columns (`adequacy_1_to_5`, `fluency_1_to_5`, `script_accuracy_1_to_5`) remain blank until scored by native Tulu reviewers.",
    ])
    return "\n".join(lines) + "\n"


def run_model_validation(
    eval_asr: bool = True,
    eval_nmt: bool = True,
    eval_kn_en: bool = True,
    force_rebuild_sets: bool = False,
    write_artifacts: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run held-out empirical validation across ASR & NMT models with 95% CIs and human review sync."""
    reg_paths = build_regression_sets(force=force_rebuild_sets, seed=seed)
    review_rows: List[Dict[str, Any]] = []

    asr_report: Dict[str, Any] = {}
    if eval_asr:
        asr_report, asr_rev = _evaluate_asr_regression(reg_paths["asr_holdout"], seed=seed)
        review_rows.extend(asr_rev)

    nmt_report: Dict[str, Any] = {}
    if eval_nmt:
        nmt_report, nmt_rev = _evaluate_nmt_regression(reg_paths["nmt_holdout"], seed=seed)
        review_rows.extend(nmt_rev)

    kn_en_report: Dict[str, Any] = {}
    if eval_kn_en:
        kn_en_report = _evaluate_kn_en_regression(reg_paths["kn_en_holdout"], seed=seed)

    human_review = sync_human_review_sheet(review_rows) if write_artifacts else {
        "total_items": len(review_rows),
        "reviewed_count": 0,
        "pending_count": len(review_rows),
        "status": "PENDING_NATIVE_SPEAKER_REVIEW",
    }

    report: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "bootstrap_resamples": 1000,
        "readiness_verdict": "EXPERIMENTAL_ALPHA",
        "regression_sets": {k: os.path.relpath(v, ROOT_DIR) for k, v in reg_paths.items()},
        "asr": asr_report,
        "nmt": nmt_report,
        "kn_en": kn_en_report,
        "human_review": human_review,
    }

    if write_artifacts:
        os.makedirs(REPORTS_DIR, exist_ok=True)
        json_path = os.path.join(REPORTS_DIR, "model_validation_report.json")
        md_path = os.path.join(REPORTS_DIR, "model_validation_report.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(_render_validation_markdown(report))
        report["artifacts"] = {
            "json": os.path.relpath(json_path, ROOT_DIR),
            "markdown": os.path.relpath(md_path, ROOT_DIR),
        }

    return report
