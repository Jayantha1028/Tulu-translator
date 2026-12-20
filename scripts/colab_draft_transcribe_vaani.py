#!/usr/bin/env python3
"""Batch draft-transcribe untranscribed ARTPARK-IISc/Vaani (audio/Tulu) shards on Colab T4.

Outputs real human-spoken 16 kHz mono WAVs plus a review-ready draft manifest CSV
(`review_status=PENDING_HUMAN_REVIEW`). Automatically skips any clip already present
in `ARTPARK-IISc/Vaani-transcription-part` (by audio path basename and SHA-256 hash)
so gold validation/test clips never leak into draft batches.

Example (Colab CLI, shard 0 first):
  colab new -s vaani_draft --gpu T4
  colab upload -s vaani_draft ~/.cache/huggingface/token /content/.hf_token
  colab exec -s vaani_draft -f scripts/colab_draft_transcribe_vaani.py
  colab download -s vaani_draft /content/vaani_draft_work/vaani_draft_manifest_s0.csv ./datasets/subsets/vaani_draft_manifest_s0.csv
  colab download -s vaani_draft /content/vaani_draft_work/vaani_draft_clips_s0.tar.gz ./datasets/subsets/vaani_draft_clips_s0.tar.gz
  colab stop -s vaani_draft

Pass flags via `colab run --keep --gpu T4 -s vaani_draft scripts/colab_draft_transcribe_vaani.py --shards 0,1`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

REPO_URL = "https://github.com/Jayantha1028/Tulu-translator.git"
VAANI_REPO = "ARTPARK-IISc/Vaani"
VAANI_TP_REPO = "ARTPARK-IISc/Vaani-transcription-part"
VAANI_TP_FILES = (
    "audio/Tulu/train-00000-of-00001.parquet",
    "audio/Tulu/validation-00000-of-00001.parquet",
    "audio/Tulu/test-00000-of-00001.parquet",
)
TOTAL_SHARDS = 9
DEFAULT_MODEL = "ARTPARK-IISc/whisper-small-vaani-tulu"
TARGET_SR = 16000
MIN_DUR_SEC = 0.50
MAX_DUR_SEC = 28.0
ALLOWED_TIG_PUNCT = set(" .,!?;:()'-\u0964\u0965" + chr(34))

DRAFT_FIELDS = [
    "audio_id",
    "audio_path",
    "shard",
    "row_index",
    "duration_sec",
    "speaker_id",
    "gender",
    "district",
    "state",
    "languages_known",
    "draft_kannada",
    "draft_tigalari",
    "draft_latin",
    "draft_model",
    "draft_language",
    "avg_token_logprob",
    "review_status",
    "verified_kannada",
    "verified_by",
    "notes",
]


def _effective_argv(argv: Optional[List[str]]) -> List[str]:
    if argv is not None:
        return argv
    raw = list(sys.argv[1:])
    if len(raw) == 2 and raw[0] == "-f" and raw[1].endswith(".json") and "kernel" in raw[1]:
        return []
    return raw


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", default="0", help="Comma-separated shard indices 0..8, or 'all'.")
    p.add_argument("--model-name", default=DEFAULT_MODEL, help="ASR model ID or base model for --adapter-dir.")
    p.add_argument("--adapter-dir", default="", help="Optional LoRA adapter dir (e.g. from colab_train_vaani_whisper.py).")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-clips", type=int, default=0, help="Optional cap across selected shards (0 = no cap).")
    p.add_argument("--min-duration", type=float, default=MIN_DUR_SEC)
    p.add_argument("--max-duration", type=float, default=MAX_DUR_SEC)
    p.add_argument("--work-dir", default="/content/vaani_draft_work")
    p.add_argument("--repo-dir", default="/content/Tulu-translator")
    p.add_argument("--hf-token-file", default="/content/.hf_token", help="Temporary token file (deleted after login).")
    p.add_argument("--skip-gold-dedup", action="store_true", default=False, help="Skip downloading Vaani-transcription-part for overlap removal.")
    p.add_argument("--skip-audio-archive", action="store_true", default=False, help="Only write draft CSV (skip tar.gz of WAVs).")
    p.add_argument("--skip-install", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", action="store_false", dest="resume")
    return p.parse_args(_effective_argv(argv))


def parse_shard_indices(spec: str) -> List[int]:
    raw = (spec or "").strip().lower()
    if raw == "all":
        return list(range(TOTAL_SHARDS))
    out: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if not (0 <= idx < TOTAL_SHARDS):
            raise ValueError(f"Shard index out of range 0..{TOTAL_SHARDS - 1}: {idx}")
        if idx not in out:
            out.append(idx)
    if not out:
        raise ValueError("No valid shard indices provided.")
    return out


def ensure_packages() -> None:
    pkgs = ["transformers>=4.46", "peft", "accelerate", "pyarrow", "soundfile", "scipy", "huggingface_hub"]
    print("[setup] Installing/verifying Python packages...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def setup_repo_imports(repo_dir: str) -> Dict[str, Callable[..., Any]]:
    if not os.path.isdir(repo_dir):
        print(f"[setup] Cloning {REPO_URL} -> {repo_dir}")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, repo_dir], check=True)
    elif os.path.isdir(os.path.join(repo_dir, ".git")):
        subprocess.run(["git", "-C", repo_dir, "pull", "--ff-only"], check=False)

    for p in (os.path.join(repo_dir, "src"), repo_dir):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    from kannada_tigalari_converter.core.kannada_tigalari import kannada_to_tigalari
    from kannada_tigalari_converter.core.tulu_phonetic import latin_to_kannada
    from kannada_tigalari_converter.lexicon.romanization_scheme import to_canonical_roman

    return {
        "kannada_to_tigalari": kannada_to_tigalari,
        "latin_to_kannada": latin_to_kannada,
        "to_canonical_roman": to_canonical_roman,
    }


def authenticate_hf(token_file: str) -> str:
    from huggingface_hub import HfApi, get_token, login

    token = None
    if token_file and os.path.isfile(token_file):
        try:
            with open(token_file, "r", encoding="utf-8") as f:
                token = f.read().strip()
        finally:
            try:
                os.remove(token_file)
                print(f"[auth] Removed temporary token file {token_file}.")
            except OSError:
                pass

    if not token:
        try:
            from google.colab import userdata  # type: ignore

            token = userdata.get("HF_TOKEN")
        except Exception:
            pass

    token = token or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError(
            "No Hugging Face token found. Upload ~/.cache/huggingface/token to "
            f"{token_file} via `colab upload` or set HF_TOKEN env var."
        )

    login(token=token, add_to_git_credential=False)
    username = str(HfApi().whoami().get("name") or "")
    print(f"[auth] Authenticated to Hugging Face as: {username}")
    return username


def collect_gold_dedup_keys() -> Tuple[Set[str], Set[str]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    gold_basenames: Set[str] = set()
    gold_sha256: Set[str] = set()
    for repo_path in VAANI_TP_FILES:
        try:
            p = hf_hub_download(repo_id=VAANI_TP_REPO, filename=repo_path, repo_type="dataset")
        except (GatedRepoError, HfHubHTTPError) as exc:
            print(
                f"[dedup] WARNING: {VAANI_TP_REPO} not accessible ({type(exc).__name__}); "
                "continuing without gold overlap hashes. Re-deduplicate against "
                f"{VAANI_TP_REPO} before promoting any clips to validation/test."
            )
            return set(), set()
        table = pq.read_table(p, columns=["audio"])
        for row in table.to_pylist():
            ao = row.get("audio")
            if not isinstance(ao, dict):
                continue
            ap = ao.get("path")
            if ap:
                gold_basenames.add(os.path.basename(str(ap)))
            ab = ao.get("bytes")
            if ab:
                gold_sha256.add(hashlib.sha256(ab).hexdigest())
    print(f"[dedup] Loaded {len(gold_sha256)} SHA-256 hashes & {len(gold_basenames)} basenames from {VAANI_TP_REPO}.")
    return gold_basenames, gold_sha256


def decode_and_gate_audio(
    audio_bytes: bytes,
    min_dur: float,
    max_dur: float,
) -> Tuple[Optional[Any], Optional[float], Optional[str]]:
    import numpy as np
    import soundfile as sf
    from scipy import signal

    try:
        samples, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    except Exception:
        return None, None, "decode_error"
    mono = samples.mean(axis=1)
    if len(mono) == 0 or not np.isfinite(mono).all():
        return None, None, "empty_or_nan"
    if sr != TARGET_SR:
        g = int(np.gcd(int(sr), TARGET_SR))
        mono = signal.resample_poly(mono, TARGET_SR // g, int(sr) // g).astype(np.float32)
    dur = len(mono) / float(TARGET_SR)
    if dur < min_dur:
        return None, None, "too_short"
    if dur > max_dur:
        return None, None, "too_long"
    if float(np.mean(np.abs(mono) >= 0.999)) > 0.01:
        return None, None, "clipped"
    if float(np.sqrt(np.mean(mono * mono))) < 0.003:
        return None, None, "too_quiet"
    if float(np.mean(np.abs(mono) < 0.005)) > 0.80:
        return None, None, "mostly_silence"
    peak = float(np.max(np.abs(mono)))
    if peak > 0.99:
        mono = (mono / peak) * 0.95
    return mono, round(dur, 3), None


def load_asr_model(args: argparse.Namespace) -> Tuple[Any, Any, str, str, str, str]:
    import torch
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    if args.adapter_dir:
        from peft import PeftModel

        summary_path = os.path.join(args.adapter_dir, "training_summary.json")
        base_model = args.model_name
        lang = "english"
        target_mode = "romanized"
        if os.path.isfile(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                s = json.load(f)
            base_model = s.get("base_model") or base_model
            lang = s.get("language") or lang
            target_mode = s.get("target_mode") or ("romanized" if lang == "english" else "kannada")
        processor = WhisperProcessor.from_pretrained(args.adapter_dir)
        model = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=torch_dtype)
        model = PeftModel.from_pretrained(model, args.adapter_dir).to(device)
        model_label = f"{base_model}+{os.path.basename(os.path.normpath(args.adapter_dir))}"
    else:
        # ARTPARK-IISc/whisper-small-vaani-tulu omits tokenizer files; load tokenizer from openai/whisper-small
        lang = "kannada"
        target_mode = "kannada"
        if args.model_name == DEFAULT_MODEL:
            fe = WhisperFeatureExtractor.from_pretrained(args.model_name)
            tok = WhisperTokenizer.from_pretrained("openai/whisper-small", language="Kannada", task="transcribe")
            processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)
        else:
            processor = WhisperProcessor.from_pretrained(args.model_name)
            processor.tokenizer.set_prefix_tokens(language=lang, task="transcribe")
        model = WhisperForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=torch_dtype).to(device)
        model_label = args.model_name

    # Avoid config.forced_decoder_ids (<|en|>) conflicting with Kannada generation_config
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = lang
    model.generation_config.task = "transcribe"
    if hasattr(model.config, "max_length"):
        model.config.max_length = None
    if hasattr(model.generation_config, "max_length"):
        model.generation_config.max_length = None
    model.eval()
    print(f"[model] Loaded '{model_label}' (lang={lang}, mode={target_mode}) on '{device}' ({torch_dtype}).")
    return model, processor, device, model_label, lang, target_mode


def transcribe_batch(
    model: Any,
    processor: Any,
    device: str,
    audios: List[Any],
    lang: str,
) -> List[Tuple[str, Optional[float]]]:
    import numpy as np
    import torch

    inputs = processor.feature_extractor(audios, sampling_rate=TARGET_SR, return_tensors="pt")
    feats = inputs.input_features.to(device)
    gen_kwargs: Dict[str, Any] = {
        "language": lang,
        "task": "transcribe",
        "max_new_tokens": 256,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    # Do NOT set no_repeat_ngram_size on Indic UTF-8 byte-BPE tokens (causes mid-codepoint U+FFFD corruption)
    if lang == "english":
        gen_kwargs["no_repeat_ngram_size"] = 3
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        gen_out = model.generate(feats, **gen_kwargs)
    texts = [
        t.strip()
        for t in processor.batch_decode(
            gen_out.sequences,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    ]
    confs: List[Optional[float]] = [None] * len(texts)
    try:
        tscores = model.compute_transition_scores(gen_out.sequences, gen_out.scores, normalize_logits=True)
        arr = tscores.detach().float().cpu().numpy()
        for i in range(arr.shape[0]):
            valid = arr[i][np.isfinite(arr[i])]
            if len(valid) > 0:
                confs[i] = round(float(np.mean(valid)), 4)
    except Exception as exc:
        print(f"[warn] Confidence scoring unavailable for batch: {exc}")
    return list(zip(texts, confs))


def clean_draft_scripts(
    raw_text: str,
    target_mode: str,
    conv: Dict[str, Callable[..., Any]],
) -> Tuple[str, str, str]:
    txt = (raw_text or "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    txt = " ".join(txt.split()).strip()
    if not txt:
        return "", "", ""
    if target_mode == "romanized":
        lat = txt
        kn = conv["latin_to_kannada"](lat)
    else:
        kn = txt
        lat = conv["to_canonical_roman"](kn).replace("\u200c", "").replace("\u200d", "").strip()
    tig = conv["kannada_to_tigalari"](kn) if kn else ""
    if any(not (0x11380 <= ord(ch) <= 0x113FF or ch.isspace() or ch in ALLOWED_TIG_PUNCT) for ch in tig):
        tig = ""
    return kn, tig, lat


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    shards = parse_shard_indices(args.shards)
    os.makedirs(args.work_dir, exist_ok=True)
    wav_dir = os.path.join(args.work_dir, "wavs_16k")
    os.makedirs(wav_dir, exist_ok=True)

    if not args.skip_install:
        ensure_packages()

    authenticate_hf(args.hf_token_file)
    conv = setup_repo_imports(args.repo_dir)

    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    gold_basenames: Set[str] = set()
    gold_sha256: Set[str] = set()
    if not args.skip_gold_dedup:
        gold_basenames, gold_sha256 = collect_gold_dedup_keys()

    tag = "all" if len(shards) == TOTAL_SHARDS else "s" + "_".join(str(s) for s in shards)
    manifest_path = os.path.join(args.work_dir, f"vaani_draft_manifest_{tag}.csv")
    existing_ids: Set[str] = set()
    if args.resume and os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("audio_id"):
                    existing_ids.add(r["audio_id"])
        print(f"[resume] Skipping {len(existing_ids)} already-transcribed clips from {manifest_path}.")
    write_header = not (args.resume and os.path.isfile(manifest_path) and existing_ids)

    model, processor, device, model_label, lang, target_mode = load_asr_model(args)

    skip_counts: Counter = Counter()
    written = 0
    total_sec = 0.0
    sample_printed = 0
    file_mode = "a" if not write_header else "w"

    with open(manifest_path, file_mode, encoding="utf-8", newline="") as mf:
        writer = csv.DictWriter(mf, fieldnames=DRAFT_FIELDS)
        if write_header:
            writer.writeheader()

        for shard_idx in shards:
            if args.max_clips and written >= args.max_clips:
                break
            shard_file = f"audio/Tulu/train-{shard_idx:05d}-of-{TOTAL_SHARDS:05d}.parquet"
            local_pq = hf_hub_download(repo_id=VAANI_REPO, filename=shard_file, repo_type="dataset")
            table = pq.read_table(local_pq)
            print(f"\n[shard {shard_idx}] Loaded {table.num_rows} rows ({os.path.getsize(local_pq) / 1e6:.1f} MB), cols={table.column_names}", flush=True)

            pending_audio: List[Any] = []
            pending_meta: List[Dict[str, Any]] = []

            def flush_batch() -> None:
                nonlocal written, total_sec, sample_printed
                if not pending_audio:
                    return
                results = transcribe_batch(model, processor, device, pending_audio, lang)
                for meta, (raw_txt, avg_lp) in zip(pending_meta, results):
                    kn, tig, lat = clean_draft_scripts(raw_txt, target_mode, conv)
                    if not kn:
                        skip_counts["empty_draft"] += 1
                        continue
                    rel_wav = os.path.join("wavs_16k", f"{meta['audio_id']}.wav")
                    abs_wav = os.path.join(args.work_dir, rel_wav)
                    if not args.skip_audio_archive:
                        sf.write(abs_wav, meta["mono"], TARGET_SR, subtype="PCM_16")
                    row_out = {
                        "audio_id": meta["audio_id"],
                        "audio_path": rel_wav,
                        "shard": shard_idx,
                        "row_index": meta["row_index"],
                        "duration_sec": f"{meta['dur']:.2f}",
                        "speaker_id": meta["speaker_id"],
                        "gender": meta["gender"],
                        "district": meta["district"],
                        "state": meta["state"],
                        "languages_known": meta["languages_known"],
                        "draft_kannada": kn,
                        "draft_tigalari": tig,
                        "draft_latin": lat,
                        "draft_model": model_label,
                        "draft_language": lang,
                        "avg_token_logprob": "" if avg_lp is None else f"{avg_lp:.4f}",
                        "review_status": "PENDING_HUMAN_REVIEW",
                        "verified_kannada": "",
                        "verified_by": "",
                        "notes": "",
                    }
                    writer.writerow(row_out)
                    written += 1
                    total_sec += meta["dur"]
                    if sample_printed < 5:
                        sample_printed += 1
                        print(f"  [sample {sample_printed}] {meta['audio_id']} ({meta['dur']:.1f}s, lp={avg_lp}): {kn}", flush=True)
                mf.flush()
                pending_audio.clear()
                pending_meta.clear()

            for row_i, row in enumerate(table.to_pylist(), start=1):
                if args.max_clips and (written + len(pending_audio)) >= args.max_clips:
                    break
                if row.get("isTranscriptionAvailable") is True:
                    skip_counts["already_transcribed_flag"] += 1
                    continue
                audio_id = f"vaani_raw_s{shard_idx}_{row_i:05d}"
                if audio_id in existing_ids:
                    skip_counts["resumed_skip"] += 1
                    continue
                ao = row.get("audio")
                if not isinstance(ao, dict) or not ao.get("bytes"):
                    skip_counts["missing_audio"] += 1
                    continue
                ab = ao["bytes"]
                ap_base = os.path.basename(str(ao.get("path") or ""))
                if not args.skip_gold_dedup:
                    if (ap_base and ap_base in gold_basenames) or hashlib.sha256(ab).hexdigest() in gold_sha256:
                        skip_counts["gold_overlap"] += 1
                        continue
                mono, dur, err = decode_and_gate_audio(ab, args.min_duration, args.max_duration)
                if err or mono is None or dur is None:
                    skip_counts[err or "audio_error"] += 1
                    continue
                pending_audio.append(mono)
                pending_meta.append({
                    "audio_id": audio_id,
                    "row_index": row_i,
                    "dur": dur,
                    "mono": mono,
                    "speaker_id": str(row.get("speakerID") or row.get("speaker_id") or ""),
                    "gender": str(row.get("gender") or ""),
                    "district": str(row.get("district") or ""),
                    "state": str(row.get("state") or ""),
                    "languages_known": str(row.get("languagesKnown") or row.get("languages_known") or ""),
                })
                if len(pending_audio) >= args.batch_size:
                    flush_batch()
            flush_batch()
            print(f"[shard {shard_idx}] Progress: {written} drafted clips ({total_sec/3600:.2f} hrs)", flush=True)

    print("\n=== DRAFT TRANSCRIPTION SUMMARY ===")
    print(f"  Manifest  : {manifest_path}")
    print(f"  Drafted   : {written} clips | {total_sec:.1f}s ({total_sec/3600:.2f} hrs)")
    print(f"  Skipped   : {dict(skip_counts)}")

    if not args.skip_audio_archive:
        archive_path = os.path.join(args.work_dir, f"vaani_draft_clips_{tag}.tar.gz")
        referenced = set()
        with open(manifest_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("audio_path"):
                    referenced.add(r["audio_path"])
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(manifest_path, arcname=os.path.basename(manifest_path))
            for rel_wav in sorted(referenced):
                abs_wav = os.path.join(args.work_dir, rel_wav)
                if os.path.isfile(abs_wav):
                    tf.add(abs_wav, arcname=rel_wav)
        print(f"  Archive   : {archive_path} ({os.path.getsize(archive_path) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
