#!/usr/bin/env python3
"""Train Whisper-LoRA on ARTPARK-IISc/Vaani-transcription-part (audio/Tulu) via Colab CLI.

Designed to run headlessly on a Google Colab T4 GPU via `google-colab-cli`:
  colab new -s vaani_tulu --gpu T4
  colab upload -s vaani_tulu ~/.cache/huggingface/token /content/.hf_token
  colab exec -s vaani_tulu -f scripts/colab_train_vaani_whisper.py
  colab download -s vaani_tulu /content/vaani_tulu_work/tulu_whisper_lora_vaani.zip ./models/tulu_whisper_lora_vaani.zip
  colab download -s vaani_tulu /content/vaani_tulu_work/real_speech_manifest_vaani.csv ./datasets/subsets/real_speech_manifest_vaani.csv
  colab stop -s vaani_tulu

Pass custom flags via `colab run --keep --gpu T4 -s vaani_tulu scripts/colab_train_vaani_whisper.py --epochs 6`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_URL = "https://github.com/Jayantha1028/Tulu-translator.git"
VAANI_TP_REPO = "ARTPARK-IISc/Vaani-transcription-part"
SPLIT_FILES = {
    "train": "audio/Tulu/train-00000-of-00001.parquet",
    "validation": "audio/Tulu/validation-00000-of-00001.parquet",
    "test": "audio/Tulu/test-00000-of-00001.parquet",
}

TARGET_SR = 16000
MIN_DUR_SEC = 0.30
MAX_DUR_SEC = 28.0
ALLOWED_TIG_PUNCT = set(" .,!?;:()'-\u0964\u0965" + chr(34))
MANIFEST_FIELDS = [
    "audio_id",
    "audio_path",
    "duration_sec",
    "tulu_kannada",
    "tulu_tigalari",
    "tulu_latin",
    "english_translation",
    "source",
    "split",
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
    p.add_argument("--model-name", default="openai/whisper-small", help="Base Whisper checkpoint.")
    p.add_argument("--target-mode", choices=("romanized", "kannada"), default="romanized")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--work-dir", default="/content/vaani_tulu_work")
    p.add_argument("--repo-dir", default="/content/Tulu-translator")
    p.add_argument("--hf-token-file", default="/content/.hf_token", help="Temporary token file (deleted after login).")
    p.add_argument("--include-existing-clean", action="store_true", default=True)
    p.add_argument("--no-existing-clean", action="store_false", dest="include_existing_clean")
    p.add_argument("--include-boli", action="store_true", default=False)
    p.add_argument("--train-phonetic-ctc", action="store_true", default=False)
    p.add_argument("--push-to-hf", action="store_true", default=False)
    p.add_argument("--hf-adapter-repo", default="", help="Defaults to <hf_user>/tulu-whisper-small-lora.")
    p.add_argument("--skip-install", action="store_true", default=False)
    return p.parse_args(_effective_argv(argv))


def ensure_packages() -> None:
    pkgs = ["transformers>=4.46", "peft", "accelerate", "pyarrow", "soundfile", "scipy", "jiwer", "huggingface_hub"]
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
    from kannada_tigalari_converter.core.tulu_phonetic_codec import encode_to_custom_code
    from kannada_tigalari_converter.lexicon.romanization_scheme import to_canonical_roman
    from kannada_tigalari_converter.scrapers.data_cleaner import DataCleaner

    return {
        "kannada_to_tigalari": kannada_to_tigalari,
        "latin_to_kannada": latin_to_kannada,
        "encode_to_custom_code": encode_to_custom_code,
        "to_canonical_roman": to_canonical_roman,
        "DataCleaner": DataCleaner,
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
    whoami = HfApi().whoami()
    username = str(whoami.get("name") or "")
    print(f"[auth] Authenticated to Hugging Face as: {username}")
    return username


def norm_key(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s\u0C80-\u0CFF\U00011380-\U000113FF]", "", (s or "").lower()).split())


def clean_vaani_text(raw: str, normalize_unicode: Callable[[str], str]) -> Optional[str]:
    if not raw:
        return None
    low = raw.lower()
    if any(bad in low for bad in ("unintelligible", "inaudible", "<unk>")):
        return None
    s = re.sub(r"</?[^>]+>\]?", " ", raw)
    s = re.sub(r"[\{\[][^{}\[\]]*[\}\]]", " ", s)
    s = s.replace("\u200c", "").replace("\u200d", "").replace("---", " ").replace("—", " ").replace("–", " ")
    s = normalize_unicode(s)
    s = re.sub(r"\s+([.,?!])", r"\1", s)
    s = " ".join(s.split()).strip()
    if sum(1 for ch in s if "\u0C80" <= ch <= "\u0CFF") < 2:
        return None
    if re.search(r"[A-Za-z0-9]", s):
        return None
    return s


def check_and_write_wav(audio_bytes: bytes, out_wav: str) -> Tuple[Optional[float], Optional[str]]:
    import numpy as np
    import soundfile as sf
    from scipy import signal

    try:
        samples, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    except Exception:
        return None, "decode_error"
    mono = samples.mean(axis=1)
    if len(mono) == 0 or not np.isfinite(mono).all():
        return None, "empty_or_nan"
    if sr != TARGET_SR:
        g = int(np.gcd(int(sr), TARGET_SR))
        mono = signal.resample_poly(mono, TARGET_SR // g, int(sr) // g).astype(np.float32)
    dur = len(mono) / float(TARGET_SR)
    if dur < MIN_DUR_SEC:
        return None, "too_short"
    if dur > MAX_DUR_SEC:
        return None, "too_long"
    if float(np.mean(np.abs(mono) >= 0.999)) > 0.01:
        return None, "clipped"
    if float(np.sqrt(np.mean(mono * mono))) < 0.003:
        return None, "too_quiet"
    if float(np.mean(np.abs(mono) < 0.005)) > 0.80:
        return None, "mostly_silence"
    peak = float(np.max(np.abs(mono)))
    if peak > 0.99:
        mono = (mono / peak) * 0.95
    sf.write(out_wav, mono, TARGET_SR, subtype="PCM_16")
    return round(dur, 3), None


def validate_scripts(kn: str, conv: Dict[str, Callable[..., Any]]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    tig = conv["kannada_to_tigalari"](kn)
    rom = conv["to_canonical_roman"](kn).replace("\u200c", "").replace("\u200d", "").strip()
    if not tig or not rom:
        return None, None, "empty_conversion"
    if any(ord(c) >= 128 for c in rom):
        return None, None, "non_ascii_roman"
    if any(not (0x11380 <= ord(ch) <= 0x113FF or ch.isspace() or ch in ALLOWED_TIG_PUNCT) for ch in tig):
        return None, None, "invalid_tigalari"
    if not conv["encode_to_custom_code"](kn):
        return None, None, "empty_codec"
    return tig, rom, None


def prepare_dataset(
    args: argparse.Namespace,
    conv: Dict[str, Callable[..., Any]],
) -> Tuple[Dict[str, List[Dict[str, str]]], str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    wav_dir = os.path.join(args.work_dir, "wavs_16k")
    os.makedirs(wav_dir, exist_ok=True)

    parquet_paths: Dict[str, str] = {}
    for split_name, repo_path in SPLIT_FILES.items():
        p = hf_hub_download(repo_id=VAANI_TP_REPO, filename=repo_path, repo_type="dataset")
        parquet_paths[split_name] = p
        print(f"[data] Downloaded {split_name:10s}: {os.path.getsize(p) / 1e6:.1f} MB")

    seen_texts = set()
    split_records: Dict[str, List[Dict[str, str]]] = {"train": [], "validation": [], "test": []}
    skip_counts: Counter = Counter()
    district_counts: Counter = Counter()
    gender_counts: Counter = Counter()
    norm_unicode = conv["DataCleaner"].normalize_unicode

    # Process test -> validation -> train so held-out splits never leak into train
    for split_name in ("test", "validation", "train"):
        table = pq.read_table(parquet_paths[split_name])
        print(f"[data] Processing {split_name}: {table.num_rows} raw rows, cols={table.column_names}")
        for i, row in enumerate(table.to_pylist(), start=1):
            raw_txt = row.get("transcript") or row.get("sentence") or row.get("text") or ""
            kn = clean_vaani_text(raw_txt, norm_unicode)
            if not kn:
                skip_counts["bad_transcript"] += 1
                continue
            nk = norm_key(kn)
            if not nk or nk in seen_texts:
                skip_counts["duplicate_text"] += 1
                continue
            tig, rom, sc_err = validate_scripts(kn, conv)
            if sc_err:
                skip_counts[sc_err] += 1
                continue
            audio_obj = row.get("audio")
            audio_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
            if not audio_bytes:
                skip_counts["missing_audio_bytes"] += 1
                continue
            audio_id = f"vaani_tp_{split_name}_{i:05d}"
            wav_path = os.path.join(wav_dir, f"{audio_id}.wav")
            dur, aud_err = check_and_write_wav(audio_bytes, wav_path)
            if aud_err or dur is None:
                if os.path.exists(wav_path):
                    os.remove(wav_path)
                skip_counts[aud_err or "audio_error"] += 1
                continue
            seen_texts.add(nk)
            district = str(row.get("district") or "unknown")
            gender = str(row.get("gender") or "unknown")
            district_counts[district] += 1
            gender_counts[gender] += 1
            split_records[split_name].append({
                "audio_id": audio_id,
                "audio_path": wav_path,
                "duration_sec": f"{dur:.2f}",
                "tulu_kannada": kn,
                "tulu_tigalari": tig or "",
                "tulu_latin": rom or "",
                "english_translation": f"Vaani Tulu ({district})",
                "source": VAANI_TP_REPO,
                "split": split_name,
            })

    if args.include_existing_clean:
        repo_manifest = os.path.join(args.repo_dir, "datasets", "subsets", "real_speech_manifest.csv")
        if os.path.isfile(repo_manifest):
            added_extra: Counter = Counter()
            with open(repo_manifest, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    src = (row.get("source") or "").strip()
                    if "Vaani" in src:
                        continue
                    if "BoLI" in src and not args.include_boli:
                        continue
                    rel_path = row["audio_path"]
                    abs_path = rel_path if os.path.isabs(rel_path) else os.path.join(args.repo_dir, rel_path)
                    if not os.path.isfile(abs_path):
                        continue
                    kn = (row.get("tulu_kannada") or "").replace("\u200c", "").replace("\u200d", "").strip()
                    nk = norm_key(kn)
                    if not nk or nk in seen_texts:
                        continue
                    tig, rom, sc_err = validate_scripts(kn, conv)
                    if sc_err:
                        continue
                    with open(abs_path, "rb") as af:
                        raw_wav = af.read()
                    audio_id = row["audio_id"]
                    wav_path = os.path.join(wav_dir, f"{audio_id}.wav")
                    dur, aud_err = check_and_write_wav(raw_wav, wav_path)
                    if aud_err or dur is None:
                        if os.path.exists(wav_path):
                            os.remove(wav_path)
                        continue
                    seen_texts.add(nk)
                    grp = "BoLI" if "BoLI" in src else ("Commons" if "Wikimedia" in src else "LanguagesHome")
                    added_extra[grp] += 1
                    split_records["train"].append({
                        "audio_id": audio_id,
                        "audio_path": wav_path,
                        "duration_sec": f"{dur:.2f}",
                        "tulu_kannada": kn,
                        "tulu_tigalari": tig or "",
                        "tulu_latin": rom or "",
                        "english_translation": row.get("english_translation", ""),
                        "source": src,
                        "split": "train",
                    })
            print("[data] Extra clean repo clips merged into train:", dict(added_extra))

    combined_manifest = os.path.join(args.work_dir, "real_speech_manifest_vaani.csv")
    with open(combined_manifest, "w", encoding="utf-8", newline="") as fc:
        wc = csv.DictWriter(fc, fieldnames=MANIFEST_FIELDS)
        wc.writeheader()
        for sp in ("train", "validation", "test"):
            sp_path = os.path.join(args.work_dir, f"manifest_{sp}.csv")
            with open(sp_path, "w", encoding="utf-8", newline="") as fs:
                ws = csv.DictWriter(fs, fieldnames=MANIFEST_FIELDS)
                ws.writeheader()
                ws.writerows(split_records[sp])
            wc.writerows(split_records[sp])

    tot_n, tot_s = 0, 0.0
    print("\n=== CLEAN GOLD DATASET SUMMARY ===")
    for sp in ("train", "validation", "test"):
        n = len(split_records[sp])
        s = sum(float(r["duration_sec"]) for r in split_records[sp])
        tot_n += n
        tot_s += s
        print(f"  {sp:10s}: {n:5d} clips | {s:7.1f}s ({s/3600:.2f} hrs)")
    print(f"  TOTAL     : {tot_n:5d} clips | {tot_s:7.1f}s ({tot_s/3600:.2f} hrs)")
    print("  Skipped   :", dict(skip_counts))
    print("  Districts :", dict(district_counts.most_common(10)))
    print("  Genders   :", dict(gender_counts))
    return split_records, combined_manifest


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    import numpy as np

    arr = np.array(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": None, "ci_95_low": None, "ci_95_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(means, 97.5)), 4),
        "n": int(len(arr)),
    }


def norm_eval(s: str) -> str:
    return norm_key(s) or "<empty>"


def train_whisper_lora(
    args: argparse.Namespace,
    split_records: Dict[str, List[Dict[str, str]]],
    conv: Dict[str, Callable[..., Any]],
) -> str:
    import jiwer
    import numpy as np
    import soundfile as sf
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup

    whisper_lang = "english" if args.target_mode == "romanized" else "kannada"
    out_adapter_dir = os.path.join(args.work_dir, "tulu_whisper_lora")
    os.makedirs(out_adapter_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[train] {args.model_name} ({args.target_mode} / language={whisper_lang}) on device='{device}'")

    processor = WhisperProcessor.from_pretrained(args.model_name)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    processor.tokenizer.set_prefix_tokens(language=whisper_lang, task="transcribe")
    model.config.forced_decoder_ids = None
    model.generation_config.language = whisper_lang
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    if hasattr(model.config, "max_length"):
        model.config.max_length = None
    if hasattr(model.generation_config, "max_length"):
        model.generation_config.max_length = None

    for param in model.parameters():
        param.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg).to(device)
    model.print_trainable_parameters()

    class VaaniWhisperDataset(Dataset):
        def __init__(self, rows: List[Dict[str, str]], target_mode: str):
            self.rows = rows
            self.target_mode = target_mode

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            r = self.rows[idx]
            audio, sr = sf.read(r["audio_path"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != TARGET_SR:
                raise ValueError(f"Expected 16kHz audio, got {sr} for {r['audio_path']}")
            feats = processor.feature_extractor(audio, sampling_rate=TARGET_SR, return_tensors="pt").input_features[0]
            target_text = r["tulu_latin"] if self.target_mode == "romanized" else r["tulu_kannada"]
            labels = processor.tokenizer(target_text).input_ids
            return {
                "audio_id": r["audio_id"],
                "input_features": feats,
                "labels": torch.tensor(labels, dtype=torch.long),
                "ref_kn": r["tulu_kannada"],
                "ref_target": target_text,
            }

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        feats = torch.stack([b["input_features"] for b in batch])
        raw_labels = [b["labels"] for b in batch]
        max_len = max(len(l) for l in raw_labels)
        padded = [
            torch.cat([l, torch.full((max_len - len(l),), -100, dtype=torch.long)]) if len(l) < max_len else l
            for l in raw_labels
        ]
        return {
            "audio_id": [b["audio_id"] for b in batch],
            "input_features": feats,
            "labels": torch.stack(padded),
            "ref_kn": [b["ref_kn"] for b in batch],
            "ref_target": [b["ref_target"] for b in batch],
        }

    train_ds = VaaniWhisperDataset(split_records["train"], args.target_mode)
    val_ds = VaaniWhisperDataset(split_records["validation"], args.target_mode)
    test_ds = VaaniWhisperDataset(split_records["test"], args.target_mode)

    pin = device == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin, collate_fn=collate_fn)

    pfx_check = train_ds[0]["labels"][:4].tolist()
    assert pfx_check == processor.tokenizer.prefix_tokens, f"Prefix mismatch: {pfx_check} != {processor.tokenizer.prefix_tokens}"
    print("[train] Verified label prefix:", processor.tokenizer.decode(pfx_check, skip_special_tokens=False))

    def evaluate_split(loader: DataLoader) -> Dict[str, Any]:
        model.eval()
        ids, preds, refs, refs_kn = [], [], [], []
        loss_sum, loss_n = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                x = batch["input_features"].to(device)
                y = batch["labels"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=pin):
                    out = model(input_features=x, labels=y)
                    loss_sum += float(out.loss.item())
                    loss_n += 1
                    gen_kwargs: Dict[str, Any] = {"max_new_tokens": 256, "use_cache": False}
                    if whisper_lang == "english":
                        gen_kwargs["no_repeat_ngram_size"] = 3
                    gen_ids = model.generate(x, **gen_kwargs)
                preds.extend([
                    p.strip()
                    for p in processor.batch_decode(
                        gen_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                ])
                refs.extend(batch["ref_target"])
                refs_kn.extend(batch["ref_kn"])
                ids.extend(batch["audio_id"])
        n_preds = [norm_eval(p) for p in preds]
        n_refs = [norm_eval(r) for r in refs]
        return {
            "loss": round(loss_sum / max(1, loss_n), 4),
            "wer": round(float(jiwer.wer(n_refs, n_preds)), 4),
            "cer": round(float(jiwer.cer(n_refs, n_preds)), 4),
            "wer_ci": bootstrap_ci([float(jiwer.wer(r, p)) for r, p in zip(n_refs, n_preds)], seed=args.seed),
            "cer_ci": bootstrap_ci([float(jiwer.cer(r, p)) for r, p in zip(n_refs, n_preds)], seed=args.seed),
            "audio_ids": ids,
            "preds": preds,
            "refs": refs,
            "refs_kn": refs_kn,
        }

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_opt_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_opt_steps * 0.1)),
        num_training_steps=total_opt_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=pin)

    history: Dict[str, Any] = {"train_loss": [], "val_loss": [], "epoch_times": []}
    best_val_loss = float("inf")
    best_adapter_state = None
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad()
        tr_loss_sum, tr_batches = 0.0, 0
        for step, batch in enumerate(train_loader, start=1):
            x = batch["input_features"].to(device)
            y = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=pin):
                loss = model(input_features=x, labels=y).loss / args.grad_accum
            scaler.scale(loss).backward()
            tr_loss_sum += float(loss.item()) * args.grad_accum
            tr_batches += 1
            if step % 50 == 0 or step == len(train_loader):
                print(f"  Epoch {epoch}/{args.epochs} | Step {step}/{len(train_loader)} | Loss: {loss.item() * args.grad_accum:.4f}", flush=True)
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        tr_loss = tr_loss_sum / max(1, tr_batches)
        model.eval()
        va_loss_sum, va_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["input_features"].to(device)
                y = batch["labels"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=pin):
                    va_loss_sum += float(model(input_features=x, labels=y).loss.item())
                    va_batches += 1
        va_loss = va_loss_sum / max(1, va_batches)
        ep_dur = time.time() - ep_t0
        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["epoch_times"].append(round(ep_dur, 1))
        marker = ""
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_adapter_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
            marker = " *best*"
        print(f"Epoch {epoch}/{args.epochs} ({ep_dur:.1f}s) | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f}{marker}", flush=True)

    if best_adapter_state:
        model.load_state_dict(best_adapter_state, strict=False)
        print(f"[train] Restored best val_loss={best_val_loss:.4f} LoRA weights.")

    print("\n[eval] Running held-out validation & test evaluation...")
    val_metrics = evaluate_split(val_loader)
    test_metrics = evaluate_split(test_loader)
    print(f"Validation -> WER: {val_metrics['wer']*100:.2f}% | CER: {val_metrics['cer']*100:.2f}% | Loss: {val_metrics['loss']}")
    print(f"Test       -> WER: {test_metrics['wer']*100:.2f}% | CER: {test_metrics['cer']*100:.2f}% | Loss: {test_metrics['loss']}")
    print(f"Test 95% CI -> WER {test_metrics['wer_ci']} | CER {test_metrics['cer_ci']}")

    pred_csv = os.path.join(args.work_dir, "test_predictions.csv")
    with open(pred_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio_id", "ref_kannada", "ref_target", "pred_raw", "pred_kannada", "pred_tigalari"])
        for aid, r_kn, r_t, p_raw in zip(test_metrics["audio_ids"], test_metrics["refs_kn"], test_metrics["refs"], test_metrics["preds"]):
            p_kn = conv["latin_to_kannada"](p_raw) if args.target_mode == "romanized" else p_raw
            p_tig = conv["kannada_to_tigalari"](p_kn)
            w.writerow([aid, r_kn, r_t, p_raw, p_kn, p_tig])

    for i in range(min(8, len(test_metrics["preds"]))):
        p_raw = test_metrics["preds"][i]
        p_kn = conv["latin_to_kannada"](p_raw) if args.target_mode == "romanized" else p_raw
        print(f"  [{i+1}] REF ({args.target_mode[:3].upper()}): {test_metrics['refs'][i]}")
        print(f"      PRED     : {p_raw} | KN: {p_kn}")

    model.save_pretrained(out_adapter_dir)
    processor.save_pretrained(out_adapter_dir)
    summary = {
        "base_model": args.model_name,
        "target_mode": args.target_mode,
        "language": whisper_lang,
        "dataset": VAANI_TP_REPO,
        "include_existing_clean_sources": args.include_existing_clean,
        "include_boli": args.include_boli,
        "device": device,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "split_counts": {k: len(v) for k, v in split_records.items()},
        "duration_sec": round(time.time() - t_start, 1),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "history": {
            **history,
            "best_val_loss": round(best_val_loss, 4),
            "eval_metrics": {
                "wer": test_metrics["wer"],
                "cer": test_metrics["cer"],
                "wer_ci": test_metrics["wer_ci"],
                "cer_ci": test_metrics["cer_ci"],
                "sample_pred": test_metrics["preds"][:5],
                "sample_ref": test_metrics["refs"][:5],
            },
            "validation_metrics": {
                "wer": val_metrics["wer"],
                "cer": val_metrics["cer"],
                "loss": val_metrics["loss"],
            },
        },
    }
    with open(os.path.join(out_adapter_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[save] Saved adapter & training_summary.json to {out_adapter_dir}")
    return out_adapter_dir


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    os.makedirs(args.work_dir, exist_ok=True)
    if not args.skip_install:
        ensure_packages()

    username = authenticate_hf(args.hf_token_file)
    conv = setup_repo_imports(args.repo_dir)
    split_records, combined_manifest = prepare_dataset(args, conv)
    out_adapter_dir = train_whisper_lora(args, split_records, conv)

    if args.train_phonetic_ctc:
        from kannada_tigalari_converter.asr.tulu_phonetic_asr import TuluPhoneticASRTrainer

        out_ctc_dir = os.path.join(args.work_dir, "tulu_phonetic_ctc")
        ctc_trainer = TuluPhoneticASRTrainer(output_dir=out_ctc_dir, lr=2e-3, weight_decay=1e-4)

        def _vaani_part(manifest_path: Any = None, val_split: float = 0.1, seed: int = 42):
            tr, _ = ctc_trainer._filter_ctc_records(split_records["train"])
            va, _ = ctc_trainer._filter_ctc_records(split_records["validation"] + split_records["test"])
            return tr, va

        ctc_trainer.partition_manifest = _vaani_part
        ctc_summary = ctc_trainer.train(epochs=60, batch_size=16)
        print("[ctc] Summary:", json.dumps(ctc_summary, indent=2))

    zip_base = os.path.join(args.work_dir, "tulu_whisper_lora_vaani")
    shutil.make_archive(zip_base, "zip", out_adapter_dir)
    zip_path = zip_base + ".zip"
    print(f"\n[done] Created {zip_path} ({os.path.getsize(zip_path) / 1e6:.2f} MB)")
    print(f"[done] Manifest: {combined_manifest}")
    print(f"[done] Predictions CSV: {os.path.join(args.work_dir, 'test_predictions.csv')}")

    if args.push_to_hf:
        from huggingface_hub import HfApi

        repo_id = args.hf_adapter_repo or f"{username}/tulu-whisper-small-lora"
        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=out_adapter_dir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {args.model_name} LoRA ({args.target_mode}) trained on {VAANI_TP_REPO}",
        )
        print(f"[done] Pushed adapter to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
