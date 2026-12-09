"""
Tulu Discrete Phonetic ASR Model & CTC Acoustic Trainer
======================================================
Trains a lightweight, high-speed acoustic phoneme model that transcribes
spoken audio (80-channel log-Mel spectrograms) into discrete 1-byte phonetic
integer IDs (TuluSymbol: 0 to 255) using Connectionist Temporal Classification (CTC).

Upgrades & Key Capabilities:
1. Zero OS / Uniscribe dependency — decodes simultaneously to Kannada, Tigalari Unicode 16.0,
   and Canonical Roman ASCII via TuluPhoneticCodec.
2. Residual 1D-CNN + LayerNorm + 3-layer Bidirectional GRU (~1.6M params).
3. SpecAugment (frequency & time masking) + waveform gain/noise perturbation.
4. CTC Prefix Beam Search decoding + Lexicon-assisted phonetic snapping.
5. Tracks real validation Symbol Error Rate (SER / PER) and Word Error Rate (WER).
"""

import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Ensure project imports
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
ROOT_DIR = os.path.dirname(PARENT_DIR)
for p in (CURRENT_DIR, PARENT_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from ..core.observability import (
        CAPABILITY_DEPENDENCY_MISSING,
        CAPABILITY_ERROR,
        CAPABILITY_MODEL_UNAVAILABLE,
        CAPABILITY_READY,
        record_service_event,
    )
except ImportError:
    from kannada_tigalari_converter.core.observability import (
        CAPABILITY_DEPENDENCY_MISSING,
        CAPABILITY_ERROR,
        CAPABILITY_MODEL_UNAVAILABLE,
        CAPABILITY_READY,
        record_service_event,
    )

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except (ImportError, ModuleNotFoundError):
    torch = None
    nn = None
    Dataset = object
    DataLoader = None

from ..core.paths import MODELS_DIR, ROOT_DIR
from ..core.tulu_phonetic_codec import (
    TuluSymbol,
    decode_from_custom_code,
    encode_to_custom_code,
)
from .tulu_audio_pipeline import AudioPreprocessor, partition_real_speech_manifest


def _levenshtein(seq_a: List[Any], seq_b: List[Any]) -> int:
    """Compute exact Levenshtein edit distance between two token or symbol sequences."""
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _spec_augment(mel: "torch.Tensor", num_freq_masks: int = 2, num_time_masks: int = 2) -> "torch.Tensor":
    """Apply SpecAugment frequency and time masking to a (n_mels, T) spectrogram."""
    augmented = mel.clone()
    n_mels, num_frames = augmented.shape
    fill_val = float(augmented.mean().item()) if num_frames > 0 else 0.0

    for _ in range(num_freq_masks):
        f_width = random.randint(0, min(12, max(1, n_mels // 4)))
        if f_width > 0 and n_mels > f_width:
            f0 = random.randint(0, n_mels - f_width)
            augmented[f0:f0 + f_width, :] = fill_val

    for _ in range(num_time_masks):
        max_t = max(1, int(num_frames * 0.15))
        t_width = random.randint(0, min(max_t, 24))
        if t_width > 0 and num_frames > t_width:
            t0 = random.randint(0, num_frames - t_width)
            augmented[:, t0:t0 + t_width] = fill_val

    return augmented


class TuluPhoneticAcousticModel(nn.Module if nn else object):
    """
    Lightweight Residual 1D-CNN + LayerNorm + Bidirectional GRU CTC Acoustic Model.
    Downsamples temporal frames cleanly by 4x and predicts over 256 discrete phonetic IDs.
    """

    def __init__(
        self,
        n_mels: int = 80,
        conv_channels: int = 192,
        hidden_dim: int = 192,
        num_layers: int = 3,
        num_classes: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.conv_channels = conv_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout_rate = dropout

        # 1. Temporal Convolutional Subsampling (exact 4x temporal reduction)
        self.conv_subsample = nn.Sequential(
            nn.Conv1d(n_mels, conv_channels, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Residual context conv block
        self.conv_res = nn.Sequential(
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(conv_channels)

        # 2. Bidirectional Recurrent Acoustic Encoder
        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # 3. Output Projection Head (exact 256 discrete phonetic classes)
        self.fc_out = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Forward pass.
        :param x: Input spectrogram of shape (B, n_mels, T)
        :return: Log-softmax emissions of shape (T_sub, B, num_classes) for CTC loss
        """
        conv_feat = self.conv_subsample(x)
        conv_feat = conv_feat + self.conv_res(conv_feat)
        conv_feat = self.norm(conv_feat.transpose(1, 2))  # (B, T_sub, conv_channels)

        gru_out, _ = self.gru(conv_feat)
        logits = self.fc_out(gru_out)  # (B, T_sub, num_classes)
        return F.log_softmax(logits.transpose(0, 1), dim=-1)

    def decode_greedy(self, x: "torch.Tensor") -> List[List[int]]:
        """Greedy CTC decoding without beam search."""
        self.eval()
        with torch.no_grad():
            log_probs = self.forward(x)  # (T_sub, B, num_classes)
            predictions = torch.argmax(log_probs, dim=-1).transpose(0, 1).cpu().numpy()

        decoded_batch = []
        blank = TuluSymbol.PAD
        for seq in predictions:
            prev = None
            collapsed = []
            for token in seq:
                if token != prev:
                    if token != blank:
                        collapsed.append(int(token))
                    prev = token
            decoded_batch.append(collapsed)
        return decoded_batch

    def decode_beam_search(
        self,
        x: "torch.Tensor",
        beam_width: int = 8,
        top_k: int = 10,
    ) -> Tuple[List[List[int]], List[float]]:
        """
        CTC prefix beam search over log-probabilities with top-K pruning per frame.
        Returns (decoded_symbol_lists, sequence_confidence_scores).
        """
        self.eval()
        with torch.no_grad():
            log_probs = self.forward(x).transpose(0, 1).cpu().numpy()  # (B, T_sub, C)

        blank = int(TuluSymbol.PAD)
        results: List[List[int]] = []
        confidences: List[float] = []

        for sample_lp in log_probs:
            # Map prefix tuple -> (log_prob_ending_blank, log_prob_ending_nonblank)
            beam: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, float("-inf"))}
            for frame_lp in sample_lp:
                top_tokens = np.argpartition(frame_lp, -top_k)[-top_k:]
                next_beam: Dict[Tuple[int, ...], Tuple[float, float]] = {}

                p_blank_frame = float(frame_lp[blank])
                for prefix, (p_b, p_nb) in beam.items():
                    p_total = _log_add(p_b, p_nb)

                    # Extend with blank
                    nb_b, nb_nb = next_beam.get(prefix, (float("-inf"), float("-inf")))
                    next_beam[prefix] = (_log_add(nb_b, p_total + p_blank_frame), nb_nb)

                    for tok in top_tokens:
                        tok_i = int(tok)
                        if tok_i == blank:
                            continue
                        p_tok = float(frame_lp[tok_i])
                        if prefix and tok_i == prefix[-1]:
                            # Repeated same symbol only collapses via preceding blank
                            s_b, s_nb = next_beam.get(prefix, (float("-inf"), float("-inf")))
                            next_beam[prefix] = (s_b, _log_add(s_nb, p_nb + p_tok))
                            ext_prefix = prefix + (tok_i,)
                            e_b, e_nb = next_beam.get(ext_prefix, (float("-inf"), float("-inf")))
                            next_beam[ext_prefix] = (e_b, _log_add(e_nb, p_b + p_tok))
                        else:
                            ext_prefix = prefix + (tok_i,)
                            e_b, e_nb = next_beam.get(ext_prefix, (float("-inf"), float("-inf")))
                            next_beam[ext_prefix] = (e_b, _log_add(e_nb, p_total + p_tok))

                # Prune to top beam_width hypotheses
                sorted_beam = sorted(
                    next_beam.items(),
                    key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                    reverse=True,
                )[:beam_width]
                beam = dict(sorted_beam)

            best_prefix, (b_lp, nb_lp) = max(
                beam.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
            )
            seq = list(best_prefix)
            total_lp = _log_add(b_lp, nb_lp)
            norm_prob = math.exp(total_lp / max(1, len(sample_lp))) if sample_lp.shape[0] > 0 else 0.0
            results.append(seq)
            confidences.append(float(min(1.0, max(0.0, norm_prob))))

        return results, confidences


class TuluPhoneticDataset(Dataset):
    """Dataset pairing 16kHz Tulu speech clips with discrete 1-byte phonetic IDs."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        target_sr: int = 16000,
        n_mels: int = 80,
        augment: bool = False,
    ):
        self.records = records
        self.target_sr = target_sr
        self.n_mels = n_mels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.records[idx]
        audio_path = item["audio_path"]
        kn_text = item.get("tulu_kannada", "")
        latin_text = item.get("tulu_latin", "")

        audio = AudioPreprocessor.load_audio(audio_path, sr=self.target_sr)
        audio = AudioPreprocessor.trim_silence(audio)

        if self.augment and len(audio) > 0:
            gain = random.uniform(0.75, 1.25)
            noise_std = random.uniform(0.0, 0.008)
            audio = np.clip(audio * gain + np.random.randn(*audio.shape).astype(np.float32) * noise_std, -1.0, 1.0)

        mel = AudioPreprocessor.compute_log_mel_spectrogram(audio, sr=self.target_sr, n_mels=self.n_mels)
        mel_tensor = torch.from_numpy(mel).float()
        if self.augment:
            mel_tensor = _spec_augment(mel_tensor)

        codes = encode_to_custom_code(kn_text) if kn_text else encode_to_custom_code(latin_text)
        if not codes:
            codes = [TuluSymbol.UNK]

        return {
            "mel": mel_tensor,
            "target": torch.tensor(codes, dtype=torch.long),
            "text_kannada": kn_text,
            "text_latin": latin_text,
        }


def phonetic_ctc_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Dynamically pad Mel spectrograms and targets for CTC training."""
    max_mel_len = max(item["mel"].shape[1] for item in batch)

    batch_mels = []
    input_lengths = []
    for item in batch:
        m = item["mel"]
        pad_size = max_mel_len - m.shape[1]
        padded = F.pad(m, (0, pad_size), mode="constant", value=0.0) if pad_size > 0 else m
        batch_mels.append(padded)
        subsampled_len = math.ceil(m.shape[1] / 4)
        input_lengths.append(subsampled_len)

    targets = [item["target"] for item in batch]
    target_lengths = [len(t) for t in targets]
    flat_targets = torch.cat(targets)

    return {
        "mels": torch.stack(batch_mels),
        "input_lengths": torch.tensor(input_lengths, dtype=torch.long),
        "targets": flat_targets,
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "raw_targets": [t.tolist() for t in targets],
        "text_kannada": [item["text_kannada"] for item in batch],
    }


class TuluPhoneticASRTrainer:
    """Trainer for the discrete phonetic CTC acoustic model on authentic Tulu speech."""

    def __init__(
        self,
        output_dir: Optional[str] = None,
        device: Optional[str] = None,
        lr: float = 2.5e-3,
        weight_decay: float = 1e-4,
    ):
        self.output_dir = output_dir or os.path.join(MODELS_DIR, "tulu_phonetic_ctc")
        os.makedirs(self.output_dir, exist_ok=True)
        self.device = self._select_device(device)
        self.lr = lr
        self.weight_decay = weight_decay

        self.model = TuluPhoneticAcousticModel(num_classes=256)
        if torch is not None:
            self.model.to(self.device)

    def _select_device(self, preferred: Optional[str]) -> str:
        if preferred:
            return preferred
        if torch is not None:
            if torch.backends.mps.is_available() and torch.backends.mps.is_built():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        return "cpu"

    @staticmethod
    def _filter_ctc_records(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """Filter unalignable ultra-short clips without altering canonical train/holdout split indices."""
        valid: List[Dict[str, Any]] = []
        skipped = 0
        for row in records:
            kn = (row.get("tulu_kannada") or "").strip()
            lat = (row.get("tulu_latin") or "").strip()
            dur = float(row.get("duration_sec", 0.0) or 0.0)
            est_frames = int(dur * 100 / 4)
            tgt_len = len(encode_to_custom_code(kn or lat))
            if dur < 0.15 or (est_frames > 0 and est_frames < tgt_len):
                skipped += 1
                continue
            valid.append({
                "audio_id": row.get("audio_id", ""),
                "audio_path": row["audio_path"],
                "tulu_kannada": kn,
                "tulu_latin": lat,
                "english_translation": (row.get("english_translation") or "").strip(),
            })
        return valid, skipped

    def partition_manifest(
        self, manifest_path: Optional[str] = None, val_split: float = 0.1, seed: int = 42
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Partition `real_speech_manifest.csv` using the shared ASR split, then filter CTC alignability per split."""
        train_pool, holdout_pool = partition_real_speech_manifest(
            manifest_path=manifest_path,
            val_split=val_split,
            seed=seed,
            min_duration_sec=0.3,
        )
        train_records, skipped_train = self._filter_ctc_records(train_pool)
        val_records, skipped_val = self._filter_ctc_records(holdout_pool)
        if skipped_train or skipped_val:
            print(
                f"[Phonetic ASR] Filtered {skipped_train} train / {skipped_val} val unalignable clips "
                f"after canonical split."
            )
        return train_records, val_records

    def load_manifest(self, manifest_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """Loads valid audio recordings from real_speech_manifest.csv, skipping corrupt tiny clips."""
        train_records, val_records = self.partition_manifest(manifest_path=manifest_path)
        return train_records + val_records

    def _evaluate_loader(self, val_loader: "DataLoader", ctc_loss_fn: Any) -> Tuple[float, float, float]:
        """Compute validation CTC loss, Symbol Error Rate (SER), and Word Error Rate (WER)."""
        self.model.eval()
        val_loss = 0.0
        val_batches = 0
        total_sym_edits = 0
        total_syms = 0
        total_word_edits = 0
        total_words = 0

        with torch.no_grad():
            for batch in val_loader:
                mels = batch["mels"].to(self.device)
                targets = batch["targets"].to(self.device)
                input_lengths = batch["input_lengths"].to(self.device)
                target_lengths = batch["target_lengths"].to(self.device)

                log_probs = self.model(mels)
                T_sub = log_probs.shape[0]
                clamped_input_lengths = torch.clamp(input_lengths, min=1, max=T_sub)
                loss = ctc_loss_fn(log_probs, targets, clamped_input_lengths, target_lengths)
                if not torch.isnan(loss) and not torch.isinf(loss):
                    val_loss += loss.item()
                    val_batches += 1

                preds = self.model.decode_greedy(mels)
                for pred_codes, ref_codes, ref_kn in zip(preds, batch["raw_targets"], batch["text_kannada"]):
                    total_sym_edits += _levenshtein(pred_codes, ref_codes)
                    total_syms += max(1, len(ref_codes))
                    pred_words = decode_from_custom_code(pred_codes, "kannada").split()
                    ref_words = ref_kn.split()
                    total_word_edits += _levenshtein(pred_words, ref_words)
                    total_words += max(1, len(ref_words))

        avg_loss = val_loss / max(1, val_batches)
        ser = total_sym_edits / max(1, total_syms)
        wer = total_word_edits / max(1, total_words)
        return avg_loss, ser, wer

    def train(
        self,
        epochs: int = 60,
        batch_size: int = 12,
        val_split: float = 0.1,
    ) -> Dict[str, Any]:
        """Execute SpecAugment + cosine-annealed CTC training on authentic Tulu speech."""
        if torch is None:
            raise RuntimeError("PyTorch is required for training.")

        train_records, val_records = self.partition_manifest(val_split=val_split, seed=42)
        if not train_records:
            raise RuntimeError("No valid audio samples found to train on.")

        print(
            f"[Phonetic ASR] Training on {len(train_records)} train / {len(val_records)} held-out Tulu clips "
            f"({epochs} epochs, device='{self.device}')..."
        )

        train_ds = TuluPhoneticDataset(train_records, augment=True)
        val_ds = TuluPhoneticDataset(val_records, augment=False)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=phonetic_ctc_collate_fn)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=phonetic_ctc_collate_fn)

        ctc_loss_fn = nn.CTCLoss(blank=TuluSymbol.PAD, zero_infinity=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        warmup_epochs = max(1, int(epochs * 0.08))

        def lr_lambda(ep: int) -> float:
            if ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            progress = float(ep - warmup_epochs) / max(1.0, float(epochs - warmup_epochs))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_ser": [], "val_wer": []}
        best_val_loss = float("inf")
        best_state = None
        best_ser = 1.0
        best_wer = 1.0

        t0 = time.time()
        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch in train_loader:
                mels = batch["mels"].to(self.device)
                targets = batch["targets"].to(self.device)
                input_lengths = batch["input_lengths"].to(self.device)
                target_lengths = batch["target_lengths"].to(self.device)

                optimizer.zero_grad()
                log_probs = self.model(mels)
                T_sub = log_probs.shape[0]
                clamped_input_lengths = torch.clamp(input_lengths, min=1, max=T_sub)

                loss = ctc_loss_fn(log_probs, targets, clamped_input_lengths, target_lengths)
                if not torch.isnan(loss) and not torch.isinf(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                    num_batches += 1

            scheduler.step()
            avg_train_loss = epoch_loss / max(1, num_batches)
            avg_val_loss, val_ser, val_wer = self._evaluate_loader(val_loader, ctc_loss_fn)

            history["train_loss"].append(round(avg_train_loss, 4))
            history["val_loss"].append(round(avg_val_loss, 4))
            history["val_ser"].append(round(val_ser, 4))
            history["val_wer"].append(round(val_wer, 4))

            if epoch % 10 == 0 or epoch == epochs or epoch == 1:
                print(
                    f"  [Epoch {epoch:02d}/{epochs:02d}] Train CTC: {avg_train_loss:.4f} | "
                    f"Val CTC: {avg_val_loss:.4f} | Val SER: {val_ser * 100:.1f}% | Val WER: {val_wer * 100:.1f}%"
                )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_ser = val_ser
                best_wer = val_wer
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        duration = time.time() - t0
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.save_model("tulu_phonetic_asr.pt")

        summary = {
            "epochs": epochs,
            "duration_sec": round(duration, 2),
            "initial_train_loss": history["train_loss"][0] if history["train_loss"] else None,
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "best_val_loss": round(best_val_loss, 4),
            "best_val_ser": round(best_ser, 4),
            "best_val_wer": round(best_wer, 4),
            "device": self.device,
            "num_samples": len(train_records) + len(val_records),
            "model_architecture": "Residual 1D-CNN + LayerNorm + 3-Layer BiGRU + CTC + SpecAugment (256 classes)",
            "output_dir": os.path.relpath(self.output_dir, ROOT_DIR),
        }
        with open(os.path.join(self.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"[Phonetic ASR] Training complete in {duration:.1f}s (best_val_loss={best_val_loss:.4f}, SER={best_ser*100:.1f}%). Saved to {self.output_dir}")
        return summary

    def save_model(self, filename: str):
        """Saves PyTorch model state dictionary and architecture metadata."""
        path = os.path.join(self.output_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "n_mels": self.model.n_mels,
            "conv_channels": self.model.conv_channels,
            "hidden_dim": self.model.hidden_dim,
            "num_layers": self.model.num_layers,
            "num_classes": self.model.num_classes,
            "dropout": self.model.dropout_rate,
        }, path)


class TuluPhoneticASRInference:
    """High-speed standalone inference engine for discrete phonetic Tulu speech recognition."""

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.device = device or ("mps" if torch and torch.backends.mps.is_available() else "cpu")
        self.model = None
        self._lexicon_words: Optional[List[str]] = None
        self.capability_state: str = CAPABILITY_MODEL_UNAVAILABLE
        self.status_reason: str = "Phonetic CTC checkpoint not loaded"

        default_path = os.path.join(MODELS_DIR, "tulu_phonetic_ctc", "tulu_phonetic_asr.pt")
        target_path = model_path or default_path
        if torch is None:
            self.capability_state = CAPABILITY_DEPENDENCY_MISSING
            self.status_reason = "PyTorch dependency missing for Phonetic CTC inference"
            record_service_event(
                "tulu-phonetic-asr",
                "dependency_missing",
                self.status_reason,
                level="ERROR",
                capability_state=CAPABILITY_DEPENDENCY_MISSING,
            )
            return
        if os.path.isfile(target_path):
            try:
                self.load(target_path)
            except Exception as err:
                self.model = None
                self.capability_state = CAPABILITY_MODEL_UNAVAILABLE
                self.status_reason = f"Failed loading Phonetic CTC checkpoint: {err}"
                record_service_event(
                    "tulu-phonetic-asr",
                    "checkpoint_load_failed",
                    self.status_reason,
                    level="ERROR",
                    capability_state=CAPABILITY_MODEL_UNAVAILABLE,
                    exc=err,
                )
        else:
            self.capability_state = CAPABILITY_MODEL_UNAVAILABLE
            self.status_reason = f"Checkpoint file not found: {target_path}"
            record_service_event(
                "tulu-phonetic-asr",
                "checkpoint_missing",
                self.status_reason,
                level="WARNING",
                capability_state=CAPABILITY_MODEL_UNAVAILABLE,
            )

    def load(self, model_path: str):
        if torch is None:
            self.capability_state = CAPABILITY_DEPENDENCY_MISSING
            self.status_reason = "PyTorch dependency missing for Phonetic CTC checkpoint load"
            record_service_event(
                "tulu-phonetic-asr",
                "dependency_missing",
                self.status_reason,
                level="ERROR",
                capability_state=CAPABILITY_DEPENDENCY_MISSING,
            )
            return
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model = TuluPhoneticAcousticModel(
            n_mels=checkpoint.get("n_mels", 80),
            conv_channels=checkpoint.get("conv_channels", 192),
            hidden_dim=checkpoint.get("hidden_dim", 192),
            num_layers=checkpoint.get("num_layers", 3),
            num_classes=checkpoint.get("num_classes", 256),
            dropout=checkpoint.get("dropout", 0.2),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.capability_state = CAPABILITY_READY
        self.status_reason = f"Loaded Phonetic CTC checkpoint from {model_path}"

    def _get_lexicon_words(self) -> List[str]:
        if self._lexicon_words is None:
            words = set()
            try:
                from ..lexicon.words_dataset_1000 import WORDS_DATASET_1000
                for item in WORDS_DATASET_1000:
                    w = (item.get("kannada") or "").strip()
                    if w and " " not in w:
                        words.add(w)
            except Exception as err:
                record_service_event(
                    "tulu-phonetic-asr",
                    "lexicon_load_failed",
                    "Unable to load rescoring lexicon; proceeding without lexicon rescoring",
                    level="WARNING",
                    exc=err,
                )
            self._lexicon_words = sorted(words)
        return self._lexicon_words

    def _rescore_kannada_words(self, text: str) -> str:
        """Apply conservative high-cutoff phonetic lexicon snapping per word."""
        if not text:
            return text
        import difflib
        lexicon = self._get_lexicon_words()
        if not lexicon:
            return text
        snapped = []
        for word in text.split():
            if len(word) < 3 or word in lexicon:
                snapped.append(word)
                continue
            matches = difflib.get_close_matches(word, lexicon, n=1, cutoff=0.84)
            snapped.append(matches[0] if matches else word)
        return " ".join(snapped)

    def transcribe(
        self,
        audio_source: Union[str, bytes, np.ndarray],
        use_beam_search: bool = True,
        lexicon_rescore: bool = True,
    ) -> Dict[str, Any]:
        """
        Transcribe audio into discrete phonetic IDs and simultaneous Kannada,
        Tigalari Unicode 16.0, and Canonical Roman ASCII text.
        """
        t0 = time.time()
        audio = AudioPreprocessor.load_audio(audio_source, sr=16000)
        audio = AudioPreprocessor.trim_silence(audio)
        dur_sec = len(audio) / 16000.0

        mel = AudioPreprocessor.compute_log_mel_spectrogram(audio, sr=16000, n_mels=80)
        if torch is None or self.model is None:
            state = CAPABILITY_DEPENDENCY_MISSING if torch is None else self.capability_state
            return {
                "discrete_codes": [],
                "discrete_hex": "",
                "kannada": "",
                "tigalari": "",
                "romanized": "",
                "confidence": 0.0,
                "latency_ms": round((time.time() - t0) * 1000.0, 2),
                "audio_duration_sec": round(dur_sec, 2),
                "device": self.device,
                "capability_state": state,
                "status_reason": self.status_reason,
            }
        mel_tensor = torch.from_numpy(mel).float().unsqueeze(0).to(self.device)

        confidence = 0.0
        if use_beam_search:
            batch_codes, batch_confs = self.model.decode_beam_search(mel_tensor, beam_width=8)
            decoded_codes = batch_codes[0]
            confidence = batch_confs[0]
        else:
            decoded_codes = self.model.decode_greedy(mel_tensor)[0]
            confidence = 0.5

        kannada_text = decode_from_custom_code(decoded_codes, "kannada") if decoded_codes else ""
        if lexicon_rescore and kannada_text:
            kannada_text = self._rescore_kannada_words(kannada_text)
            decoded_codes = encode_to_custom_code(kannada_text) if kannada_text else decoded_codes
        tigalari_text = decode_from_custom_code(decoded_codes, "tigalari") if decoded_codes else ""
        roman_text = decode_from_custom_code(decoded_codes, "roman") if decoded_codes else ""

        latency = (time.time() - t0) * 1000.0

        return {
            "discrete_codes": decoded_codes,
            "discrete_hex": bytes(decoded_codes).hex(" ") if decoded_codes else "",
            "kannada": kannada_text,
            "tigalari": tigalari_text,
            "romanized": roman_text,
            "confidence": round(confidence, 4),
            "latency_ms": round(latency, 2),
            "audio_duration_sec": round(dur_sec, 2),
            "device": self.device,
            "capability_state": CAPABILITY_READY,
            "status_reason": self.status_reason,
        }
