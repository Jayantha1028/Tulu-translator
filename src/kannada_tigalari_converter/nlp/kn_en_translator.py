"""
kannada_tigalari_converter.nlp.kn_en_translator
===============================================
Kannada (Romanized) -> English Machine Translation Engine.
Provides both a fast deterministic syntactic/lexicon engine and an Attention-based
PyTorch Encoder-Decoder GRU (`MicroSeq2SeqModel`) trained on Romanized Kannada <-> English pairs.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
ROOT_DIR = os.path.dirname(PARENT_DIR)
for p in (CURRENT_DIR, PARENT_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from kannada_tigalari_converter.core.paths import MODELS_DIR, resolve_dataset_path
from kannada_tigalari_converter.lexicon.romanization_scheme import to_canonical_roman

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None


DEFAULT_ASCII_CHARS = (
    [chr(c) for c in range(32, 127)]
)


class CharVocab:
    """Compact ASCII character vocabulary for Seq2Seq NMT (<150 tokens, zero Indic OOV)."""

    PAD_ID = 0
    SOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self, extra_tokens: Optional[List[str]] = None):
        tokens = ["<pad>", "<sos>", "<eos>", "<unk>"] + (extra_tokens or []) + DEFAULT_ASCII_CHARS
        seen = set()
        self.itos: List[str] = []
        for t in tokens:
            if t not in seen:
                seen.add(t)
                self.itos.append(t)
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, prefix_token: Optional[str] = None, max_len: int = 96) -> List[int]:
        ids = []
        if prefix_token and prefix_token in self.stoi:
            ids.append(self.stoi[prefix_token])
        for ch in text[: max_len - 2 - len(ids)]:
            ids.append(self.stoi.get(ch, self.UNK_ID))
        ids.append(self.EOS_ID)
        return ids

    def decode(self, ids: List[int]) -> str:
        chars = []
        for idx in ids:
            if idx == self.EOS_ID:
                break
            if idx in (self.PAD_ID, self.SOS_ID, self.UNK_ID):
                continue
            tok = self.itos[idx] if 0 <= idx < len(self.itos) else ""
            if len(tok) == 1:
                chars.append(tok)
        return "".join(chars).strip()


class MicroSeq2SeqModel(nn.Module if nn is not None else object):
    """
    Lightweight Bidirectional GRU + Luong Attention Seq2Seq model for Romanized ASCII translation.
    """

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, hidden_dim: int = 96):
        if nn is None:
            return
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.hidden_dim = hidden_dim
        self.embedding_src = nn.Embedding(src_vocab_size, hidden_dim, padding_idx=0)
        self.encoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.embedding_tgt = nn.Embedding(tgt_vocab_size, hidden_dim, padding_idx=0)
        self.decoder = nn.GRU(hidden_dim, hidden_dim * 2, batch_first=True)
        self.attn_proj = nn.Linear(hidden_dim * 2, hidden_dim * 2, bias=False)
        self.fc_combine = nn.Linear(hidden_dim * 4, hidden_dim * 2)
        self.fc_out = nn.Linear(hidden_dim * 2, tgt_vocab_size)

    def _attend(self, dec_states: Any, enc_out: Any, src_mask: Optional[Any] = None) -> Any:
        # dec_states: (B, T_tgt, 2H), enc_out: (B, T_src, 2H)
        keys = self.attn_proj(enc_out)  # (B, T_src, 2H)
        scores = torch.bmm(dec_states, keys.transpose(1, 2)) / math.sqrt(self.hidden_dim * 2)
        if src_mask is not None:
            scores = scores.masked_fill(src_mask.unsqueeze(1) == 0, -1e9)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights, enc_out)  # (B, T_tgt, 2H)
        return torch.tanh(self.fc_combine(torch.cat([dec_states, context], dim=-1)))

    def forward(self, src: Any, tgt: Any) -> Any:
        src_mask = (src != 0)
        embedded_src = self.embedding_src(src)
        enc_out, enc_hidden = self.encoder(embedded_src)
        dec_hidden = torch.cat((enc_hidden[0], enc_hidden[1]), dim=1).unsqueeze(0)
        embedded_tgt = self.embedding_tgt(tgt)
        dec_out, _ = self.decoder(embedded_tgt, dec_hidden)
        attended = self._attend(dec_out, enc_out, src_mask)
        return self.fc_out(attended)

    def decode_greedy(self, src: Any, sos_id: int = 1, eos_id: int = 2, max_len: int = 72) -> Tuple[List[int], float]:
        self.eval()
        with torch.no_grad():
            src_mask = (src != 0)
            enc_out, enc_hidden = self.encoder(self.embedding_src(src))
            dec_hidden = torch.cat((enc_hidden[0], enc_hidden[1]), dim=1).unsqueeze(0)
            cur_tok = torch.tensor([[sos_id]], dtype=torch.long, device=src.device)
            out_ids: List[int] = []
            log_probs: List[float] = []
            for _ in range(max_len):
                emb = self.embedding_tgt(cur_tok)
                dec_out, dec_hidden = self.decoder(emb, dec_hidden)
                attended = self._attend(dec_out, enc_out, src_mask)
                logits = self.fc_out(attended[:, -1, :])
                lprobs = torch.log_softmax(logits, dim=-1)
                next_val, next_id = torch.max(lprobs, dim=-1)
                tok_i = int(next_id.item())
                if tok_i == eos_id:
                    break
                out_ids.append(tok_i)
                log_probs.append(float(next_val.item()))
                # Stop early if autoregressive decode enters a repeating character cycle
                cycle_hit = False
                for period in range(4, 15):
                    if len(out_ids) >= period * 3 and out_ids[-period:] == out_ids[-2 * period:-period] == out_ids[-3 * period:-2 * period]:
                        out_ids = out_ids[:-2 * period]
                        cycle_hit = True
                        break
                if cycle_hit:
                    break
                cur_tok = next_id.unsqueeze(0)
        conf = math.exp(sum(log_probs) / max(1, len(log_probs))) if log_probs else 0.0
        return out_ids, float(min(1.0, max(0.0, conf)))


def _pad_sequences(seqs: List[List[int]], pad_id: int = 0) -> "torch.Tensor":
    max_len = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (max_len - len(s)) for s in seqs], dtype=torch.long)


def train_kn_en_seq2seq(
    corpus_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 3e-3,
    hidden_dim: int = 112,
) -> Dict[str, Any]:
    """Train MicroSeq2SeqModel on kn_en_parallel_romanized.csv and save checkpoint + metrics."""
    if torch is None:
        raise RuntimeError("PyTorch is required to train MicroSeq2SeqModel.")

    c_path = corpus_path or resolve_dataset_path("kn_en_parallel_romanized.csv", prefer_subsets=True)
    if not os.path.isfile(c_path):
        raise FileNotFoundError(f"Corpus not found: {c_path}")

    pairs: List[Tuple[str, str]] = []
    with open(c_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = (row.get("kannada_romanized") or "").strip().lower()
            tgt = (row.get("english") or "").strip()
            if src and tgt:
                pairs.append((src, tgt))

    vocab = CharVocab()
    random.seed(42)
    random.shuffle(pairs)
    split = max(1, int(len(pairs) * 0.9))
    train_pairs, val_pairs = pairs[:split], pairs[split:]

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = MicroSeq2SeqModel(len(vocab), len(vocab), hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=CharVocab.PAD_ID)

    t0 = time.time()
    best_val_loss = float("inf")
    best_state = None
    last_train_loss = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_pairs)
        ep_loss = 0.0
        batches = 0
        for i in range(0, len(train_pairs), batch_size):
            chunk = train_pairs[i : i + batch_size]
            src_batch = _pad_sequences([vocab.encode(s) for s, _ in chunk]).to(device)
            tgt_raw = [vocab.encode(t) for _, t in chunk]
            tgt_in = _pad_sequences([[CharVocab.SOS_ID] + t[:-1] for t in tgt_raw]).to(device)
            tgt_out = _pad_sequences(tgt_raw).to(device)

            optimizer.zero_grad()
            logits = model(src_batch, tgt_in)
            loss = loss_fn(logits.reshape(-1, len(vocab)), tgt_out.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            batches += 1

        scheduler.step()
        last_train_loss = ep_loss / max(1, batches)

        model.eval()
        with torch.no_grad():
            src_v = _pad_sequences([vocab.encode(s) for s, _ in val_pairs]).to(device)
            tgt_v_raw = [vocab.encode(t) for _, t in val_pairs]
            tgt_v_in = _pad_sequences([[CharVocab.SOS_ID] + t[:-1] for t in tgt_v_raw]).to(device)
            tgt_v_out = _pad_sequences(tgt_v_raw).to(device)
            val_logits = model(src_v, tgt_v_in)
            val_loss = float(loss_fn(val_logits.reshape(-1, len(vocab)), tgt_v_out.reshape(-1)).item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    out_dir = output_dir or os.path.join(MODELS_DIR, "kn_en_seq2seq")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "kn_en_seq2seq.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "src_vocab_size": len(vocab),
        "tgt_vocab_size": len(vocab),
        "hidden_dim": hidden_dim,
    }, ckpt_path)

    summary = {
        "epochs": epochs,
        "num_pairs": len(pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "final_train_loss": round(last_train_loss, 4),
        "best_val_loss": round(best_val_loss, 4),
        "device": device,
        "duration_sec": round(time.time() - t0, 2),
        "checkpoint": os.path.relpath(ckpt_path, ROOT_DIR),
    }
    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


class KannadaEnglishTranslator:
    """
    Experimental Kannada (Romanized) -> English Translator.
    Combines exact corpus phrase index, Attention Seq2Seq (`MicroSeq2SeqModel`),
    and morphological suffix composition.
    """

    PHRASE_CACHE: Dict[str, str] = {
        "nimma hesareenu": "What is your name?",
        "neevu ellige hooguttiddeeri": "Where are you going?",
        "tumbaa dhanyavaadagaLu": "Thank you very much.",
        "dhanyavaadagaLu": "Thank you.",
        "ninne jooraagi maLe baMditu": "It rained heavily yesterday.",
        "naanu manege hooguttiddEne": "I am going home.",
        "naanu manege hooguttEne": "I will go home.",
        "ivattu habbada dina": "Today is a festival day.",
        "namage neeru bEku": "We need water.",
        "avanu oLLeya huDuga": "He is a good boy.",
        "avaLu shaalege hoodaLu": "She went to school.",
        "illi banni": "Come here.",
        "alli kuLitukoLLi": "Sit there.",
        "idara bele eShTu": "How much does this cost?",
        "ooTa aayitaa": "Did you have food?",
        "shubhOdaya": "Good morning.",
        "shubha raatri": "Good night.",
        "matte sigoona": "See you again.",
        "kannaDa bhaaShe suMdaravaagide": "Kannada language is beautiful.",
        "solmelu": "Thank you / Greetings.",
        "namaskaara": "Hello / Respectful greeting.",
    }

    CASE_SUFFIXES = [
        ("ge", "to "),
        ("alli", "in "),
        ("inda", "from "),
        ("oMdiGe", "with "),
        ("annu", ""),
        ("da", "of "),
        ("na", "of "),
    ]

    PRONOUN_MAP = {
        "naanu": "I",
        "naavu": "we",
        "neenu": "you",
        "neevu": "you",
        "avanu": "he",
        "avaLu": "she",
        "avaru": "they",
        "idu": "this",
        "adu": "that",
        "namage": "to us",
        "nanage": "to me",
        "nimage": "to you",
    }

    VERB_MAP = {
        "hoog": "go",
        "bar": "come",
        "tin": "eat",
        "kudi": "drink",
        "nODu": "see",
        "maaDu": "do",
        "hELu": "say",
        "kELu": "ask",
        "ir": "be",
    }

    def __init__(self, parallel_corpus_path: Optional[str] = None, model_path: Optional[str] = None):
        self.corpus_path = parallel_corpus_path or resolve_dataset_path("kn_en_parallel_romanized.csv", prefer_subsets=True)
        self.model_path = model_path or os.path.join(MODELS_DIR, "kn_en_seq2seq", "kn_en_seq2seq.pt")
        self.phrase_dict: Dict[str, str] = dict(self.PHRASE_CACHE)
        self._seq2seq_model = None
        self._seq2seq_vocab = None
        self.capability_state: str = "fallback_used"
        self.status_reason: str = "Using phrase-cache / morphology lookup until neural Seq2Seq model loads"
        self._load_corpus()

    def _load_corpus(self):
        if os.path.isfile(self.corpus_path):
            try:
                with open(self.corpus_path, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        kn_rom = (row.get("kannada_romanized") or "").strip().lower()
                        en = (row.get("english") or "").strip()
                        clean_key = re.sub(r"[^\w\s]", "", kn_rom).strip()
                        if clean_key and en:
                            self.phrase_dict[clean_key] = en
            except Exception as e:
                from ..core.observability import CAPABILITY_ERROR, record_service_event
                self.status_reason = f"Failed reading parallel corpus CSV: {e}"
                record_service_event("kn-en-nmt", "corpus_load_failed", self.status_reason, level="ERROR", capability_state=CAPABILITY_ERROR, exc=e)

    def _ensure_neural_model(self) -> bool:
        from ..core.observability import (
            CAPABILITY_DEPENDENCY_MISSING,
            CAPABILITY_MODEL_UNAVAILABLE,
            CAPABILITY_READY,
            record_service_event,
        )
        if self._seq2seq_model is not None:
            self.capability_state = CAPABILITY_READY
            return True
        if torch is None:
            self.capability_state = CAPABILITY_DEPENDENCY_MISSING
            self.status_reason = "PyTorch dependency missing for KN-EN Seq2Seq model"
            record_service_event("kn-en-nmt", "dependency_missing", self.status_reason, level="WARNING", capability_state=CAPABILITY_DEPENDENCY_MISSING)
            return False
        if not os.path.isfile(self.model_path):
            self.capability_state = CAPABILITY_MODEL_UNAVAILABLE
            self.status_reason = f"KN-EN Seq2Seq checkpoint not found at {self.model_path}"
            record_service_event("kn-en-nmt", "model_unavailable", self.status_reason, level="WARNING", capability_state=CAPABILITY_MODEL_UNAVAILABLE)
            return False
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
            vocab = CharVocab()
            model = MicroSeq2SeqModel(
                src_vocab_size=ckpt.get("src_vocab_size", len(vocab)),
                tgt_vocab_size=ckpt.get("tgt_vocab_size", len(vocab)),
                hidden_dim=ckpt.get("hidden_dim", 112),
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._seq2seq_vocab = vocab
            self._seq2seq_model = model
            self.capability_state = CAPABILITY_READY
            self.status_reason = f"Loaded KN-EN Seq2Seq checkpoint from {self.model_path}"
            return True
        except Exception as e:
            self.capability_state = CAPABILITY_MODEL_UNAVAILABLE
            self.status_reason = f"Failed loading KN-EN Seq2Seq checkpoint: {e}"
            record_service_event("kn-en-nmt", "checkpoint_load_failed", self.status_reason, level="ERROR", capability_state=CAPABILITY_MODEL_UNAVAILABLE, exc=e)
            return False

    def get_capability_status(self) -> Dict[str, Any]:
        loaded = self._ensure_neural_model()
        return {
            "ready": loaded,
            "capability_state": self.capability_state,
            "reason": self.status_reason,
            "model_path": self.model_path,
        }

    def translate_neural(self, text: str) -> Tuple[str, float]:
        """Run trained MicroSeq2SeqModel directly on normalized Romanized Kannada input."""
        clean = text.strip()
        if any(0x0C80 <= ord(c) <= 0x0CFF for c in clean):
            clean = to_canonical_roman(clean)
        if not clean or not self._ensure_neural_model():
            return "", 0.0
        src_ids = torch.tensor([self._seq2seq_vocab.encode(clean.lower())], dtype=torch.long)
        pred_ids, conf = self._seq2seq_model.decode_greedy(
            src_ids, sos_id=CharVocab.SOS_ID, eos_id=CharVocab.EOS_ID
        )
        return self._seq2seq_vocab.decode(pred_ids), conf

    def translate(self, text: str) -> str:
        """Translates Romanized or Kannada-script text to English."""
        if not text or not text.strip():
            return ""

        clean_text = text.strip()
        if any(0x0C80 <= ord(c) <= 0x0CFF for c in clean_text):
            clean_text = to_canonical_roman(clean_text)

        lookup_key = re.sub(r"[^\w\s]", "", clean_text).lower().strip()
        if lookup_key in self.phrase_dict:
            return self.phrase_dict[lookup_key]

        words = clean_text.split()
        translated_tokens: List[str] = []
        matched_count = 0

        for w in words:
            w_clean = re.sub(r"[^\w]", "", w)
            w_lower = w_clean.lower()

            if w_lower in self.phrase_dict:
                translated_tokens.append(self.phrase_dict[w_lower])
                matched_count += 1
                continue

            if w_lower in self.PRONOUN_MAP:
                translated_tokens.append(self.PRONOUN_MAP[w_lower])
                matched_count += 1
                continue

            case_found = False
            for suf, prep in self.CASE_SUFFIXES:
                if w_lower.endswith(suf) and len(w_lower) > len(suf):
                    stem = w_lower[: -len(suf)]
                    if stem in self.phrase_dict:
                        translated_tokens.append(f"{prep}{self.phrase_dict[stem]}".strip())
                        case_found = True
                        matched_count += 1
                        break
            if case_found:
                continue

            verb_found = False
            for root, eng_root in self.VERB_MAP.items():
                if w_lower.startswith(root):
                    if "utt" in w_lower or "uttid" in w_lower:
                        translated_tokens.append(f"is {eng_root}ing")
                    elif "d" in w_lower or "t" in w_lower:
                        translated_tokens.append(f"{eng_root}ed")
                    else:
                        translated_tokens.append(eng_root)
                    verb_found = True
                    matched_count += 1
                    break
            if verb_found:
                continue

            translated_tokens.append(w_clean)

        # When rule coverage is weak, prefer neural Seq2Seq if trained checkpoint is confident
        if words and (matched_count / len(words)) < 0.6:
            neural_out, conf = self.translate_neural(clean_text)
            if neural_out and conf >= 0.45:
                return neural_out

        output = " ".join(translated_tokens)
        if output:
            output = output[0].upper() + output[1:]
            if clean_text.endswith("?"):
                output += "?"
            elif not output.endswith((".", "!", "?")):
                output += "."
        return output


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Translate Romanized Kannada to English")
    parser.add_argument("text", type=str, nargs="?", default="nimma hesareenu?", help="Input Romanized Kannada text")
    parser.add_argument("--train", action="store_true", help="Train Attention Seq2Seq model on KN-EN parallel corpus")
    args = parser.parse_args()

    if args.train:
        summary = train_kn_en_seq2seq()
        print("KN-EN Training Summary:", json.dumps(summary, indent=2))
        return

    translator = KannadaEnglishTranslator()
    out = translator.translate(args.text)
    print(f"KN (Romanized): {args.text}")
    print(f"EN (English)  : {out}")


if __name__ == "__main__":
    main()
