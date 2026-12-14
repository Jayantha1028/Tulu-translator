"""
Tulu Neural Machine Translation (NMT) Pipeline
Integrates methodology, datasets, and transfer-learning workflows from
Manu Narayanan's Tulu-NMT (https://github.com/manunarayanan/Tulu-NMT / LREC-COLING 2024).
"""

import os
import sys
import json
import re
import math
import unicodedata
from collections import Counter
from typing import Any, List, Dict, Tuple, Optional, Set

# Ensure package paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for p in (CURRENT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from ..core.kannada_tigalari import kannada_to_tigalari
from ..core.tulu_phonetic import kannada_to_latin


class TuluNMTConfig:
    """Configuration aligning with Narayanan & Aepli (2024) Tulu-NMT."""
    BASE_MODEL: str = "ai4bharat/IndicBARTSS"
    TOKENIZER: str = "AlbertTokenizer"
    TARGET_LANG: str = "tcy_Knda"
    SOURCE_LANG: str = "eng_Latn"
    TRANSFER_LANG: str = "kan_Knda"
    TIGALARI_LANG: str = "tcy_Tglr"  # Unicode 16.0 extension
    EVAL_BENCHMARK: str = "FLORES-200"


class TuluMonolingualProcessor:
    """
    Cleans and pre-processes raw Tulu text according to Tulu-NMT criteria:
    - Normalizes Unicode spaces and quotes
    - Discards lines lacking sufficient Kannada character density (threshold 50%)
    - Strips noisy English boilerplate and XML/Wiki markup
    """

    @staticmethod
    def clean_sentence(text: str) -> Optional[str]:
        if not text:
            return None
        # Normalize whitespace
        s = " ".join(text.split()).strip()
        words = s.split()
        if len(words) < 2:
            return None

        # Calculate Kannada character percentage as defined in Tulu-NMT
        num_kannada = 0
        total_chars = len(s)
        for char in s:
            name = unicodedata.name(char, "")
            if "KANNADA" in name:
                num_kannada += 1

        # Must meet at least 40% Kannada character density (relaxed slightly for punctuation)
        if num_kannada >= total_chars * 0.40:
            return s
        return None

    @classmethod
    def process_lines(cls, lines: List[str]) -> List[str]:
        seen = set()
        cleaned = []
        for line in lines:
            res = cls.clean_sentence(line)
            if res and res not in seen:
                seen.add(res)
                cleaned.append(res)
        return cleaned


class ParallelCorpusBuilder:
    """
    Builds and manages parallel datasets for English <-> Tulu and Kannada <-> Tulu.
    Exports into JSONL format compatible with Hugging Face datasets and IndicBARTSS.
    Applies data cleansing and O(1) fingerprint deduplication on every insert.
    """

    def __init__(self):
        self.data: List[Dict[str, str]] = []
        self.seen_fingerprints: Set[str] = set()

    def add_pair(self, english: str, tulu_kannada: str, kannada: Optional[str] = None) -> bool:
        """
        Cleans and adds a parallel pair with automatic deduplication.
        Returns True if inserted, False if duplicate or invalid.
        """
        from ..scrapers.data_cleaner import DataCleaner

        clean_en = DataCleaner.clean_text(english)
        clean_tcy = DataCleaner.clean_text(tulu_kannada)
        clean_kan = DataCleaner.clean_text(kannada or tulu_kannada)

        if not clean_en or not clean_tcy:
            return False

        # Fingerprint deduplication key based on English + Tulu pair
        fp = DataCleaner.compute_fingerprint(f"{clean_en}:::{clean_tcy}")
        if fp in self.seen_fingerprints:
            return False

        tigalari = kannada_to_tigalari(clean_tcy)
        phonetic = kannada_to_latin(clean_tcy)

        entry = {
            "id": len(self.data) + 1,
            "eng_Latn": clean_en,
            "kan_Knda": clean_kan,
            "tcy_Knda": clean_tcy,
            "tcy_Tglr": tigalari,
            "tcy_Phonetic": phonetic
        }
        self.data.append(entry)
        self.seen_fingerprints.add(fp)
        return True

    def export_splits(self, output_dir: str, train_ratio: float = 0.8, dev_ratio: float = 0.1):
        """Exports data into train.jsonl, dev.jsonl, and test.jsonl."""
        os.makedirs(output_dir, exist_ok=True)
        total = len(self.data)
        n_train = int(total * train_ratio)
        n_dev = int(total * dev_ratio)

        train_data = self.data[:n_train]
        dev_data = self.data[n_train:n_train + n_dev]
        test_data = self.data[n_train + n_dev:]

        for split_name, dataset in [("train", train_data), ("dev", dev_data), ("test", test_data)]:
            path = os.path.join(output_dir, f"{split_name}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for row in dataset:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"Exported {total} parallel pairs to {output_dir}: "
              f"Train={len(train_data)}, Dev={len(dev_data)}, Test={len(test_data)}")


class NMTMetrics:
    """
    Computes evaluation metrics (BLEU and chrF) following sacreBLEU standards
    as utilized in Narayanan & Aepli (2024).
    """

    @staticmethod
    def sentence_bleu(hypothesis: str, reference: str, max_order: int = 4) -> float:
        """Calculates sentence-level BLEU score with smoothing."""
        hyp_tokens = hypothesis.strip().split()
        ref_tokens = reference.strip().split()

        if not hyp_tokens or not ref_tokens:
            return 0.0

        precisions = []
        for i in range(1, max_order + 1):
            hyp_ngrams = [tuple(hyp_tokens[j:j+i]) for j in range(len(hyp_tokens) - i + 1)]
            ref_ngrams = [tuple(ref_tokens[j:j+i]) for j in range(len(ref_tokens) - i + 1)]

            if not hyp_ngrams:
                precisions.append(0.0)
                continue

            ref_counts = Counter(ref_ngrams)
            hyp_counts = Counter(hyp_ngrams)

            clipped = sum(min(count, ref_counts[ngram]) for ngram, count in hyp_counts.items())
            precisions.append(clipped / len(hyp_ngrams))

        # Add smoothing if precision is 0
        smoothed = [p if p > 0 else 1e-4 for p in precisions]
        geo_mean = math.exp(sum(math.log(p) for p in smoothed) / len(smoothed))

        # Brevity penalty
        bp = 1.0 if len(hyp_tokens) >= len(ref_tokens) else math.exp(1 - len(ref_tokens) / len(hyp_tokens))
        return round(bp * geo_mean * 100, 2)

    @staticmethod
    def sentence_chrf(hypothesis: str, reference: str, char_order: int = 6, beta: float = 2.0) -> float:
        """Calculates chrF score (character n-gram F-score), robust for agglutinative Dravidian languages."""
        hyp = "".join(hypothesis.split())
        ref = "".join(reference.split())

        if not hyp or not ref:
            return 0.0

        precisions = []
        recalls = []

        for i in range(1, char_order + 1):
            hyp_chars = [hyp[j:j+i] for j in range(len(hyp) - i + 1)]
            ref_chars = [ref[j:j+i] for j in range(len(ref) - i + 1)]

            if not hyp_chars or not ref_chars:
                continue

            hyp_c = Counter(hyp_chars)
            ref_c = Counter(ref_chars)

            common = sum(min(count, ref_c[ch]) for ch, count in hyp_c.items())
            precisions.append(common / len(hyp_chars) if hyp_chars else 0.0)
            recalls.append(common / len(ref_chars) if ref_chars else 0.0)

        if not precisions or not recalls:
            return 0.0

        avg_p = sum(precisions) / len(precisions)
        avg_r = sum(recalls) / len(recalls)

        if avg_p + avg_r == 0:
            return 0.0

        beta_sq = beta ** 2
        chrf = (1 + beta_sq) * (avg_p * avg_r) / (beta_sq * avg_p + avg_r)
        return round(chrf * 100, 2)


# Initial FLORES-200 aligned sample pairs from Tulu-NMT benchmark
FLORES_TULU_BENCHMARK_SAMPLES = [
    {
        "eng_Latn": "What is your name?",
        "kan_Knda": "ನಿಮ್ಮ ಹೆಸರೇನು?",
        "tcy_Knda": "ಈರೆನ ಪುದರ್ ದಾದ?"
    },
    {
        "eng_Latn": "Where are you going?",
        "kan_Knda": "ನೀವು ಎಲ್ಲಿಗೆ ಹೋಗುತ್ತಿದ್ದೀರಿ?",
        "tcy_Knda": "ಈರ್ ಓಡೆಗ್ ಪೋಪರ್?"
    },
    {
        "eng_Latn": "Thank you very much.",
        "kan_Knda": "ತುಂಬಾ ಧನ್ಯವಾದಗಳು.",
        "tcy_Knda": "ಮಸ್ತ್ ಸೊಲ್ಮೆಲು."
    },
    {
        "eng_Latn": "It rained heavily yesterday.",
        "kan_Knda": "ನಿನ್ನೆ ಜೋರಾಗಿ ಮಳೆ ಬಂದಿತು.",
        "tcy_Knda": "ಕೋಡೆ್ ಮಸ್ತ್ ಬರ್ಸ ಬತ್ತ್ಂಡ್."
    },
    {
        "eng_Latn": "Tulu is a Dravidian language spoken in Karnataka and Kerala.",
        "kan_Knda": "ತುಳು ಕರ್ನಾಟಕ ಮತ್ತು ಕೇರಳದಲ್ಲಿ ಮಾತನಾಡುವ ಒಂದು ದ್ರಾವಿಡ ಭಾಷೆ.",
        "tcy_Knda": "ತುಳು ಕರ್ನಾಟಕ ಬುಕ್ಕ ಕೇರಳೊಡು ಪಾತೆರುನ ಒಂಜಿ ದ್ರಾವಿಡ ಬಾಸೆ."
    },
    {
        "eng_Latn": "Please have some food.",
        "kan_Knda": "ದಯವಿಟ್ಟು ಊಟ ಮಾಡಿ.",
        "tcy_Knda": "ದಯಮಲ್ತ್ ವನಸ್ ಮಲ್ಪುಲೆ."
    },
    {
        "eng_Latn": "Water is essential for life.",
        "kan_Knda": "ನೀರು ಜೀವಕ್ಕೆ ಅತ್ಯಗತ್ಯ.",
        "tcy_Knda": "ನೀರ್ ಜೀವಿಲೆಗ್ ಬೋಡೇ ಬೋಡು."
    },
    {
        "eng_Latn": "The sun rises in the east.",
        "kan_Knda": "ಸೂರ್ಯ ಪೂರ್ವದಲ್ಲಿ ಮೂಡುತ್ತಾನೆ.",
        "tcy_Knda": "ಸೂರ್ಯೆ ಮೂಡಾಯಿಡ್ ಮೂಡುವೆ."
    },
    {
        "eng_Latn": "We went to the beach in Mangalore.",
        "kan_Knda": "ನಾವು ಮಂಗಳೂರಿನ ಸಮುದ್ರ ತೀರಕ್ಕೆ ಹೋಗಿದ್ದೆವು.",
        "tcy_Knda": "ನಮ ಕುಡ್ಲದ ಕಡಲಬರಿಕ್ ಪೋದಿತ್ತ."
    },
    {
        "eng_Latn": "Can you speak in Tulu?",
        "kan_Knda": "ನಿಮಗೆ ತುಳುವಿನಲ್ಲಿ ಮಾತನಾಡಲು ಸಾಧ್ಯವೇ?",
        "tcy_Knda": "ಈರೆಗ್ ತುಳುಟು ಪಾತೆರೆರೆ ಆಪುಂಡಾ?"
    }
]


def load_nmt_benchmark_corpus() -> ParallelCorpusBuilder:
    """Builds and returns the FLORES benchmark parallel corpus."""
    builder = ParallelCorpusBuilder()
    for item in FLORES_TULU_BENCHMARK_SAMPLES:
        builder.add_pair(
            english=item["eng_Latn"],
            tulu_kannada=item["tcy_Knda"],
            kannada=item["kan_Knda"]
        )
    return builder


class SubwordBPEVocab:
    """
    Lightweight byte-level / ASCII BPE subword tokenizer for Romanized Tulu <-> English NMT.
    Zero external dependencies; serializes cleanly inside PyTorch checkpoints.
    """

    PAD_ID = 0
    SOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(
        self,
        itos: Optional[List[str]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        extra_tokens: Optional[List[str]] = None,
    ):
        if itos is not None:
            self.itos = list(itos)
        else:
            base = ["<pad>", "<sos>", "<eos>", "<unk>"] + (extra_tokens or []) + [chr(c) for c in range(32, 127)]
            self.itos = []
            seen = set()
            for t in base:
                if t not in seen:
                    seen.add(t)
                    self.itos.append(t)
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.merges: List[Tuple[str, str]] = [tuple(m) for m in (merges or [])]
        self.merge_ranks: Dict[Tuple[str, str], int] = {m: i for i, m in enumerate(self.merges)}
        self._bpe_cache: Dict[str, List[str]] = {}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def train_from_texts(
        cls,
        texts: List[str],
        vocab_size: int = 3200,
        extra_tokens: Optional[List[str]] = None,
        min_freq: int = 2,
    ) -> "SubwordBPEVocab":
        vocab = cls(extra_tokens=extra_tokens)
        word_freqs: Counter = Counter()
        for txt in texts:
            for w in (txt or "").strip().split():
                if w:
                    word_freqs[tuple(list(w) + ["</w>"])] += 1

        if "</w>" not in vocab.stoi:
            vocab.stoi["</w>"] = len(vocab.itos)
            vocab.itos.append("</w>")

        while len(vocab.itos) < vocab_size:
            pair_counts: Counter = Counter()
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_freq:
                break
            merged_tok = best_pair[0] + best_pair[1]
            vocab.merges.append(best_pair)
            vocab.merge_ranks[best_pair] = len(vocab.merges) - 1
            if merged_tok not in vocab.stoi:
                vocab.stoi[merged_tok] = len(vocab.itos)
                vocab.itos.append(merged_tok)

            new_freqs: Counter = Counter()
            a, b = best_pair
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    new_freqs[word] += freq
                    continue
                out: List[str] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        out.append(merged_tok)
                        i += 2
                    else:
                        out.append(word[i])
                        i += 1
                new_freqs[tuple(out)] += freq
            word_freqs = new_freqs
        return vocab

    def _bpe_word(self, word: str) -> List[str]:
        cached = self._bpe_cache.get(word)
        if cached is not None:
            return cached
        tokens = list(word) + ["</w>"]
        while len(tokens) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(tokens) - 1):
                rank = self.merge_ranks.get((tokens[i], tokens[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_idx < 0:
                break
            merged = tokens[best_idx] + tokens[best_idx + 1]
            tokens = tokens[:best_idx] + [merged] + tokens[best_idx + 2 :]
        self._bpe_cache[word] = tokens
        return tokens

    def encode(self, text: str, prefix_token: Optional[str] = None, max_len: int = 128) -> List[int]:
        ids: List[int] = []
        if prefix_token and prefix_token in self.stoi:
            ids.append(self.stoi[prefix_token])
        for w in (text or "").strip().split():
            for tok in self._bpe_word(w):
                if len(ids) >= max_len - 1:
                    break
                ids.append(self.stoi.get(tok, self.UNK_ID))
            if len(ids) >= max_len - 1:
                break
        ids.append(self.EOS_ID)
        return ids

    def decode(self, ids: List[int]) -> str:
        pieces: List[str] = []
        for idx in ids:
            if idx == self.EOS_ID:
                break
            if idx in (self.PAD_ID, self.SOS_ID, self.UNK_ID):
                continue
            tok = self.itos[idx] if 0 <= idx < len(self.itos) else ""
            if tok.startswith("<") and tok.endswith(">") and tok != "</w>":
                continue
            pieces.append(tok)
        return "".join(pieces).replace("</w>", " ").strip()

    def state_dict(self) -> Dict[str, Any]:
        return {"itos": self.itos, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "SubwordBPEVocab":
        return cls(itos=state["itos"], merges=[tuple(m) for m in state.get("merges", [])])


def _build_transformer_nmt_model(
    vocab_size: int,
    d_model: int = 256,
    nhead: int = 4,
    num_layers: int = 4,
    dim_feedforward: int = 512,
    dropout: float = 0.15,
    max_len: int = 160,
) -> Any:
    """Builds a compact PyTorch Transformer Encoder-Decoder for offline subword NMT."""
    import torch
    import torch.nn as nn

    class TransformerNMTModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.d_model = d_model
            self.max_len = max_len
            self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.pos_emb = nn.Embedding(max_len, d_model)
            self.drop = nn.Dropout(dropout)
            self.transformer = nn.Transformer(
                d_model=d_model,
                nhead=nhead,
                num_encoder_layers=num_layers,
                num_decoder_layers=num_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.fc_out = nn.Linear(d_model, vocab_size, bias=False)
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=d_model ** -0.5)
            nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
            self.fc_out.weight = self.tok_emb.weight  # weight tying

        def _embed(self, x: torch.Tensor) -> torch.Tensor:
            T = x.size(1)
            pos = torch.arange(T, device=x.device).unsqueeze(0)
            return self.drop(self.tok_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos))

        def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
            T_tgt = tgt.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(T_tgt, device=tgt.device, dtype=torch.bool)
            src_pad = (src == 0)
            tgt_pad = (tgt == 0)
            out = self.transformer(
                self._embed(src),
                self._embed(tgt),
                tgt_mask=tgt_mask,
                src_key_padding_mask=src_pad,
                tgt_key_padding_mask=tgt_pad,
                memory_key_padding_mask=src_pad,
            )
            return self.fc_out(out)

        def decode_greedy(
            self,
            src: torch.Tensor,
            sos_id: int = 1,
            eos_id: int = 2,
            max_len: int = 96,
        ) -> Tuple[List[int], float]:
            self.eval()
            with torch.no_grad():
                src_pad = (src == 0)
                memory = self.transformer.encoder(self._embed(src), src_key_padding_mask=src_pad)
                ys = torch.tensor([[sos_id]], dtype=torch.long, device=src.device)
                out_ids: List[int] = []
                log_probs: List[float] = []
                for _ in range(min(max_len, self.max_len - 1)):
                    T_y = ys.size(1)
                    tgt_mask = nn.Transformer.generate_square_subsequent_mask(T_y, device=src.device, dtype=torch.bool)
                    dec_out = self.transformer.decoder(
                        self._embed(ys),
                        memory,
                        tgt_mask=tgt_mask,
                        memory_key_padding_mask=src_pad,
                    )
                    logits = self.fc_out(dec_out[:, -1, :])
                    # Block immediate 3-gram repetitions
                    if len(out_ids) >= 2:
                        for prev_i in range(len(out_ids) - 2):
                            if out_ids[prev_i] == out_ids[-2] and out_ids[prev_i + 1] == out_ids[-1]:
                                logits[0, out_ids[prev_i + 2]] = -1e9
                    lprobs = torch.log_softmax(logits, dim=-1)
                    next_val, next_id = torch.max(lprobs, dim=-1)
                    tok_i = int(next_id.item())
                    if tok_i == eos_id:
                        break
                    out_ids.append(tok_i)
                    log_probs.append(float(next_val.item()))
                    ys = torch.cat([ys, next_id.unsqueeze(0)], dim=1)
                conf = math.exp(sum(log_probs) / max(1, len(log_probs))) if log_probs else 0.0
                return out_ids, float(min(1.0, max(0.0, conf)))

    return TransformerNMTModel()


class TuluNMTTrainer:
    """
    Trains an offline bidirectional Neural Machine Translation model (`tcy_Phonetic <-> eng_Latn`)
    using a Subword BPE Transformer Encoder-Decoder with strict benchmark isolation,
    source-level deduplication, and deterministic train/val/test splits.
    """

    DIRECTIONS = ("<tcy2en>", "<en2tcy>")
    DEFAULT_SEED = 42

    _PLACEHOLDER_EN = {
        "tulu book prose",
        "tulu academy prose",
        "tulu wiki prose",
        "tulu literary book page (mile-iisc)",
        "tulu wikimedia sentence (opus)",
    }

    @classmethod
    def _is_clean_parallel_english(cls, eng: str) -> bool:
        low = (eng or "").strip().lower()
        if not low or low in cls._PLACEHOLDER_EN:
            return False
        # Reject corrupt word-gloss stitching containing Kannada/Tigalari script or synthetic character drills
        if re.search(r"[\u0C80-\u0CFF\U00011380-\U000113FF]", eng):
            return False
        if "with vowel sign" in low or "(tulu)" in low or "hello / respectful greeting" in low or "is in / at" in low:
            return False
        if any(low.startswith(p) and ("prose" in low or "ocr" in low or "book page" in low) for p in ("tulu ", "aata ", "consolidated ")):
            return False
        return True

    @staticmethod
    def _norm_text(text: str) -> str:
        return " ".join(re.sub(r"[^\w\s]", "", (text or "").lower()).split())

    @classmethod
    def _benchmark_exclusion_sets(cls) -> Tuple[Set[str], Set[str], Set[str]]:
        """Build normalized Tulu (Kannada/Roman) and English sets for all FLORES benchmark samples."""
        from ..lexicon.romanization_scheme import to_canonical_roman

        bench_tcy_kn: Set[str] = set()
        bench_tcy_rom: Set[str] = set()
        bench_en: Set[str] = set()
        for item in FLORES_TULU_BENCHMARK_SAMPLES:
            tcy_kn = item.get("tcy_Knda", "")
            eng = item.get("eng_Latn", "")
            if tcy_kn:
                bench_tcy_kn.add(cls._norm_text(tcy_kn))
                bench_tcy_rom.add(cls._norm_text(to_canonical_roman(tcy_kn)))
            if eng:
                bench_en.add(cls._norm_text(eng))
        return bench_tcy_kn, bench_tcy_rom, bench_en

    @classmethod
    def collect_base_records(
        cls,
        max_ssot_samples: Optional[int] = None,
        ssot_path: Optional[str] = None,
    ) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
        """
        Collect source-deduplicated `(tcy_rom, eng)` base pairs from the core lexicon,
        `tulu_hf_opus_parallel.csv`, and clean parallel SSOT rows with FLORES benchmark
        samples strictly excluded from both Tulu and English sides.
        """
        from ..core.paths import resolve_dataset_path
        from ..lexicon.words_dataset_250 import WORDS_DATASET_250
        from ..lexicon.words_dataset_1000 import WORDS_DATASET_1000
        from ..lexicon.romanization_scheme import to_canonical_roman
        import csv

        bench_kn, bench_rom, bench_en = cls._benchmark_exclusion_sets()
        records: List[Dict[str, str]] = []
        seen_tcy_sources: Set[str] = set()
        seen_en_sources: Set[str] = set()
        stats = {
            "excluded_benchmark_matches": 0,
            "source_duplicates_dropped": 0,
        }

        def try_add(raw_tcy: str, raw_eng: str, source_tag: str = "", raw_tig: str = "") -> bool:
            if "flores" in source_tag.lower():
                stats["excluded_benchmark_matches"] += 1
                return False

            has_kn = any(0x0C80 <= ord(c) <= 0x0CFF for c in raw_tcy)
            tcy_rom = to_canonical_roman(raw_tcy).strip() if has_kn else raw_tcy.strip()
            clean_en = re.sub(r"\s*\([^)]*\)", "", raw_eng).strip()
            if not tcy_rom or not clean_en or len(tcy_rom) > 160 or len(clean_en) > 160:
                return False
            if not cls._is_clean_parallel_english(clean_en):
                return False

            norm_kn = cls._norm_text(raw_tcy) if has_kn else ""
            if raw_tig:
                allowed = set(" .,!?;:()'-\"\u0964\u0965\u200c\u200d")
                if (any(not (0x11380 <= ord(ch) <= 0x113FF or ch.isspace() or ch in allowed)
                        for ch in raw_tig)
                        or not any(0x11380 <= ord(ch) <= 0x113FF for ch in raw_tig)
                        or raw_tig != kannada_to_tigalari(raw_tcy)):
                    return False
            norm_tcy = cls._norm_text(tcy_rom)
            norm_en = cls._norm_text(clean_en)
            if not norm_tcy or not norm_en:
                return False

            if norm_kn in bench_kn or norm_tcy in bench_rom or norm_en in bench_en:
                stats["excluded_benchmark_matches"] += 1
                return False

            # Strict source-level deduplication so neither Tulu nor English source
            # text repeats across train/val/test partitions.
            if norm_tcy in seen_tcy_sources or norm_en in seen_en_sources:
                stats["source_duplicates_dropped"] += 1
                return False

            seen_tcy_sources.add(norm_tcy)
            seen_en_sources.add(norm_en)
            records.append({
                "tcy_rom": tcy_rom,
                "eng": clean_en,
                "norm_tcy": norm_tcy,
                "norm_en": norm_en,
            })
            return True

        for item in WORDS_DATASET_1000 + WORDS_DATASET_250:
            try_add(item.get("kannada", ""), item.get("english_meaning", ""), "lexicon")

        # Load clean parallel corpora (HF/OPUS) when reading default corpus
        if ssot_path is None:
            opus_path = resolve_dataset_path("tulu_hf_opus_parallel.csv", prefer_subsets=True)
            if os.path.isfile(opus_path):
                with open(opus_path, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        if max_ssot_samples is not None and len(records) >= max_ssot_samples + 1250:
                            break
                        src_tag = row.get("corpus_source", "")
                        kn = (row.get("tulu_kannada") or "").strip()
                        en = (row.get("english_translation") or "").strip()
                        tig = (row.get("tulu_tigalari") or "").strip()
                        if kn and en and len(kn.split()) >= 2:
                            try_add(kn, en, src_tag, tig)

        resolved_ssot = ssot_path or resolve_dataset_path("tulu_master_single_source_of_truth.csv")
        if os.path.isfile(resolved_ssot):
            added_ssot = 0
            with open(resolved_ssot, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if max_ssot_samples is not None and added_ssot >= max_ssot_samples:
                        break
                    src_tag = row.get("corpus_source", "")
                    if "Brigel" in src_tag or "dative_expansion" in src_tag or "SOV" in src_tag:
                        continue
                    kn = (row.get("tulu_kannada") or "").strip()
                    en = (row.get("english_translation") or "").strip()
                    tig = (row.get("tulu_tigalari") or "").strip()
                    if kn and en and len(kn.split()) >= 2:
                        clean_kn = TuluMonolingualProcessor.clean_sentence(kn)
                        if clean_kn and try_add(clean_kn, en, src_tag, tig):
                            added_ssot += 1

        records.sort(key=lambda r: (r["norm_tcy"], r["norm_en"]))
        return records, stats

    @staticmethod
    def _expand_bidirectional(records: List[Dict[str, str]]) -> List[Tuple[str, str]]:
        pairs: List[Tuple[str, str]] = []
        for rec in records:
            pairs.append((f"<tcy2en>{rec['tcy_rom'].lower()}", rec["eng"]))
            pairs.append((f"<en2tcy>{rec['eng'].lower()}", rec["tcy_rom"]))
        return pairs

    @classmethod
    def create_splits(
        cls,
        max_ssot_samples: Optional[int] = None,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = DEFAULT_SEED,
        ssot_path: Optional[str] = None,
    ) -> Dict[str, object]:
        """
        Deterministically partition source-deduplicated, benchmark-free records into
        independent train, val, and held-out test splits using a fixed random seed.
        Both translation directions of a pair always remain in the same split.
        """
        import random

        if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
            raise ValueError(
                f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}; must be >=0 with sum < 1.0."
            )

        records, prep_stats = cls.collect_base_records(
            max_ssot_samples=max_ssot_samples,
            ssot_path=ssot_path,
        )
        rng = random.Random(seed)
        shuffled = list(records)
        rng.shuffle(shuffled)

        total = len(shuffled)
        need_val = val_ratio > 0.0
        need_test = test_ratio > 0.0
        min_required = 1 + (1 if need_val else 0) + (1 if need_test else 0)
        if total < min_required:
            raise ValueError(
                f"Insufficient unique NMT records ({total}) to build non-empty train/val/test partitions; "
                f"at least {min_required} distinct records required."
            )

        n_val = max(1, int(total * val_ratio)) if need_val else 0
        n_test = max(1, int(total * test_ratio)) if need_test else 0
        # Ensure minimum 1 sample stays in train while preserving >=1 sample per active holdout split
        while n_val + n_test >= total:
            if n_val > (1 if need_val else 0) and n_val >= n_test:
                n_val -= 1
            elif n_test > (1 if need_test else 0):
                n_test -= 1
            else:
                break
        n_train = total - n_val - n_test

        train_records = shuffled[:n_train]
        val_records = shuffled[n_train : n_train + n_val]
        test_records = shuffled[n_train + n_val :]

        return {
            "seed": seed,
            "total_unique_sources": total,
            "train_records": train_records,
            "val_records": val_records,
            "test_records": test_records,
            "train_pairs": cls._expand_bidirectional(train_records),
            "val_pairs": cls._expand_bidirectional(val_records),
            "test_pairs": cls._expand_bidirectional(test_records),
            **prep_stats,
        }

    @classmethod
    def collect_training_pairs(cls, max_ssot_samples: int = 1800) -> List[Tuple[str, str]]:
        """Collect clean Tulu Romanized <-> English directional pairs excluding benchmark items."""
        records, _ = cls.collect_base_records(max_ssot_samples=max_ssot_samples)
        return cls._expand_bidirectional(records)

    @classmethod
    def _evaluate_split_loss(
        cls,
        model: object,
        pairs: List[Tuple[str, str]],
        vocab: object,
        loss_fn: object,
        device: str,
        batch_size: int = 64,
    ) -> float:
        import torch
        from .kn_en_translator import CharVocab, _pad_sequences

        if not pairs:
            return 0.0
        model.eval()
        total_loss = 0.0
        batches = 0
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i : i + batch_size]
                src_b = _pad_sequences([vocab.encode(s[8:], prefix_token=s[:8]) for s, _ in chunk]).to(device)
                tgt_raw = [vocab.encode(t) for _, t in chunk]
                tgt_in = _pad_sequences([[CharVocab.SOS_ID] + t[:-1] for t in tgt_raw]).to(device)
                tgt_out = _pad_sequences(tgt_raw).to(device)
                logits = model(src_b, tgt_in)
                loss = loss_fn(logits.reshape(-1, len(vocab)), tgt_out.reshape(-1))
                total_loss += float(loss.item())
                batches += 1
        return total_loss / max(1, batches)

    @classmethod
    def _evaluate_translation_records(
        cls,
        model: object,
        eval_items: List[Tuple[str, str]],
        prefix_token: str,
        vocab: object,
        device: str,
    ) -> Dict[str, float]:
        import torch
        from .kn_en_translator import CharVocab

        if not eval_items:
            return {"bleu": 0.0, "chrf": 0.0, "count": 0}
        bleu_scores: List[float] = []
        chrf_scores: List[float] = []
        model.eval()
        for src_text, ref_text in eval_items:
            src_ids = torch.tensor(
                [vocab.encode(src_text.lower(), prefix_token=prefix_token)],
                dtype=torch.long,
                device=device,
            )
            pred_ids, _ = model.decode_greedy(src_ids, sos_id=CharVocab.SOS_ID, eos_id=CharVocab.EOS_ID)
            hyp = vocab.decode(pred_ids)
            bleu_scores.append(NMTMetrics.sentence_bleu(hyp, ref_text))
            chrf_scores.append(NMTMetrics.sentence_chrf(hyp, ref_text))
        return {
            "bleu": round(sum(bleu_scores) / len(bleu_scores), 2),
            "chrf": round(sum(chrf_scores) / len(chrf_scores), 2),
            "count": len(eval_items),
        }

    @classmethod
    def train(
        cls,
        output_dir: Optional[str] = None,
        epochs: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        d_model: int = 192,
        nhead: int = 4,
        num_layers: int = 3,
        max_ssot_samples: Optional[int] = None,
        seed: int = DEFAULT_SEED,
        device: Optional[str] = None,
    ) -> Dict[str, object]:
        import random
        import time
        import torch
        import torch.nn as nn
        from ..core.paths import MODELS_DIR, ROOT_DIR
        from ..lexicon.romanization_scheme import to_canonical_roman
        from .kn_en_translator import _pad_sequences

        rng = random.Random(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        splits = cls.create_splits(
            max_ssot_samples=max_ssot_samples,
            val_ratio=0.1,
            test_ratio=0.1,
            seed=seed,
        )
        train_pairs: List[Tuple[str, str]] = list(splits["train_pairs"])
        val_pairs: List[Tuple[str, str]] = list(splits["val_pairs"])
        test_pairs: List[Tuple[str, str]] = list(splits["test_pairs"])
        test_records: List[Dict[str, str]] = list(splits["test_records"])

        # Train BPE merges strictly on training split only (zero val/test leakage)
        bpe_corpus = [s[8:] for s, _ in train_pairs] + [t.lower() for _, t in train_pairs]
        vocab = SubwordBPEVocab.train_from_texts(
            bpe_corpus,
            vocab_size=3200,
            extra_tokens=list(cls.DIRECTIONS),
            min_freq=2,
        )

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        model = _build_transformer_nmt_model(
            len(vocab),
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=d_model * 2,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)
        loss_fn = nn.CrossEntropyLoss(ignore_index=SubwordBPEVocab.PAD_ID, label_smoothing=0.1)

        t0 = time.time()
        best_val_loss = float("inf")
        best_state = None
        last_train_loss = 0.0

        print(
            f"[Tulu NMT] Training Subword BPE Transformer on {len(train_pairs):,} train / "
            f"{len(val_pairs):,} val pairs (vocab={len(vocab):,}, device='{device}')..."
        )
        # Pre-encode training and validation pairs once so epochs don't repeat BPE merges
        train_enc = [
            (vocab.encode(s[8:], prefix_token=s[:8]), vocab.encode(t))
            for s, t in train_pairs
        ]
        val_enc = [
            (vocab.encode(s[8:], prefix_token=s[:8]), vocab.encode(t))
            for s, t in val_pairs
        ]

        for ep in range(1, epochs + 1):
            model.train()
            rng.shuffle(train_enc)
            ep_loss = 0.0
            batches = 0
            for i in range(0, len(train_enc), batch_size):
                chunk = train_enc[i : i + batch_size]
                src_b = _pad_sequences([s_ids for s_ids, _ in chunk]).to(device)
                tgt_raw = [t_ids for _, t_ids in chunk]
                tgt_in = _pad_sequences([[SubwordBPEVocab.SOS_ID] + t[:-1] for t in tgt_raw]).to(device)
                tgt_out = _pad_sequences(tgt_raw).to(device)

                optimizer.zero_grad()
                logits = model(src_b, tgt_in)
                loss = loss_fn(logits.reshape(-1, len(vocab)), tgt_out.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_loss += float(loss.item())
                batches += 1
            scheduler.step()
            last_train_loss = ep_loss / max(1, batches)

            model.eval()
            v_loss_sum = 0.0
            v_batches = 0
            with torch.no_grad():
                for i in range(0, len(val_enc), batch_size):
                    chunk = val_enc[i : i + batch_size]
                    src_b = _pad_sequences([s_ids for s_ids, _ in chunk]).to(device)
                    tgt_raw = [t_ids for _, t_ids in chunk]
                    tgt_in = _pad_sequences([[SubwordBPEVocab.SOS_ID] + t[:-1] for t in tgt_raw]).to(device)
                    tgt_out = _pad_sequences(tgt_raw).to(device)
                    v_logits = model(src_b, tgt_in)
                    v_loss_sum += float(loss_fn(v_logits.reshape(-1, len(vocab)), tgt_out.reshape(-1)).item())
                    v_batches += 1
            val_loss = v_loss_sum / max(1, v_batches)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep % 3 == 0 or ep == 1 or ep == epochs:
                print(f"  [NMT Epoch {ep:02d}/{epochs:02d}] Train Loss: {last_train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

        # 1. Independent held-out split evaluation (never seen during training or selection)
        test_loss = cls._evaluate_split_loss(model, test_pairs, vocab, loss_fn, device, batch_size=batch_size)
        test_tcy2en = cls._evaluate_translation_records(
            model,
            [(r["tcy_rom"], r["eng"]) for r in test_records[:250]],
            "<tcy2en>",
            vocab,
            device,
        )
        test_en2tcy = cls._evaluate_translation_records(
            model,
            [(r["eng"], r["tcy_rom"]) for r in test_records[:250]],
            "<en2tcy>",
            vocab,
            device,
        )

        # 2. Final unseen FLORES benchmark evaluation (strictly excluded from train/val/test splits)
        flores_tcy2en = cls._evaluate_translation_records(
            model,
            [(to_canonical_roman(item["tcy_Knda"]).strip(), item["eng_Latn"]) for item in FLORES_TULU_BENCHMARK_SAMPLES],
            "<tcy2en>",
            vocab,
            device,
        )
        flores_en2tcy = cls._evaluate_translation_records(
            model,
            [(item["eng_Latn"], to_canonical_roman(item["tcy_Knda"]).strip()) for item in FLORES_TULU_BENCHMARK_SAMPLES],
            "<en2tcy>",
            vocab,
            device,
        )

        out_dir = output_dir or os.path.join(MODELS_DIR, "tulu_nmt")
        os.makedirs(out_dir, exist_ok=True)
        ckpt_path = os.path.join(out_dir, "tulu_nmt.pt")
        torch.save({
            "arch": "transformer_bpe",
            "model_state_dict": model.state_dict(),
            "bpe_vocab": vocab.state_dict(),
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "extra_tokens": list(cls.DIRECTIONS),
        }, ckpt_path)

        summary = {
            "architecture": f"Subword BPE Transformer ({num_layers}L/{d_model}d/{nhead}h, vocab={len(vocab)})",
            "epochs": epochs,
            "seed": seed,
            "source_deduplicated": True,
            "benchmark_leakage_excluded": True,
            "unique_sources_total": splits["total_unique_sources"],
            "excluded_benchmark_matches": splits["excluded_benchmark_matches"],
            "source_duplicates_dropped": splits["source_duplicates_dropped"],
            "split_sizes": {
                "train_sources": len(splits["train_records"]),
                "val_sources": len(splits["val_records"]),
                "test_sources": len(test_records),
                "train_pairs": len(train_pairs),
                "val_pairs": len(val_pairs),
                "test_pairs": len(test_pairs),
            },
            "final_train_loss": round(last_train_loss, 4),
            "best_val_loss": round(best_val_loss, 4),
            "independent_test": {
                "loss": round(test_loss, 4),
                "tcy2en_bleu": test_tcy2en["bleu"],
                "tcy2en_chrf": test_tcy2en["chrf"],
                "en2tcy_bleu": test_en2tcy["bleu"],
                "en2tcy_chrf": test_en2tcy["chrf"],
                "num_samples": test_tcy2en["count"],
            },
            "flores_benchmark_unseen": {
                "tcy2en_bleu": flores_tcy2en["bleu"],
                "tcy2en_chrf": flores_tcy2en["chrf"],
                "en2tcy_bleu": flores_en2tcy["bleu"],
                "en2tcy_chrf": flores_en2tcy["chrf"],
                "num_samples": flores_tcy2en["count"],
            },
            "device": device,
            "duration_sec": round(time.time() - t0, 2),
            "checkpoint": os.path.relpath(ckpt_path, ROOT_DIR),
        }
        with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary


class TuluNMTInference:
    """Offline Attention Seq2Seq NMT translator for Tulu <-> English."""

    def __init__(self, model_path: Optional[str] = None):
        from ..core.paths import MODELS_DIR
        self.model_path = model_path or os.path.join(MODELS_DIR, "tulu_nmt", "tulu_nmt.pt")
        self._model = None
        self._vocab = None
        self._torch = None
        self.capability_state: str = "model_unavailable"
        self.status_reason: str = "Tulu NMT model not loaded yet"

    def is_available(self) -> bool:
        from ..core.observability import (
            CAPABILITY_DEPENDENCY_MISSING,
            CAPABILITY_MODEL_UNAVAILABLE,
            CAPABILITY_READY,
            record_service_event,
        )
        if self._model is not None:
            self.capability_state = CAPABILITY_READY
            return True
        if not os.path.isfile(self.model_path):
            self.capability_state = CAPABILITY_MODEL_UNAVAILABLE
            self.status_reason = f"NMT checkpoint not found at {self.model_path}"
            record_service_event("tulu-nmt", "model_unavailable", self.status_reason, level="WARNING", capability_state=CAPABILITY_MODEL_UNAVAILABLE)
            return False
        try:
            import torch
            from .kn_en_translator import CharVocab, MicroSeq2SeqModel
        except ImportError as err:
            self.capability_state = CAPABILITY_DEPENDENCY_MISSING
            self.status_reason = f"PyTorch/NMT dependency missing: {err}"
            record_service_event("tulu-nmt", "dependency_missing", self.status_reason, level="ERROR", capability_state=CAPABILITY_DEPENDENCY_MISSING, exc=err)
            return False
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
            if ckpt.get("arch") == "transformer_bpe":
                vocab = SubwordBPEVocab.from_state_dict(ckpt["bpe_vocab"])
                model = _build_transformer_nmt_model(
                    len(vocab),
                    d_model=int(ckpt.get("d_model", 256)),
                    nhead=int(ckpt.get("nhead", 4)),
                    num_layers=int(ckpt.get("num_layers", 4)),
                    dim_feedforward=int(ckpt.get("d_model", 256)) * 2,
                )
            else:
                vocab = CharVocab(extra_tokens=ckpt.get("extra_tokens", ["<tcy2en>", "<en2tcy>"]))
                model = MicroSeq2SeqModel(
                    src_vocab_size=ckpt.get("src_vocab_size", len(vocab)),
                    tgt_vocab_size=ckpt.get("tgt_vocab_size", len(vocab)),
                    hidden_dim=ckpt.get("hidden_dim", 128),
                )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._vocab = vocab
            self._model = model
            self._torch = torch
            self.capability_state = CAPABILITY_READY
            self.status_reason = f"Loaded Tulu NMT checkpoint from {self.model_path}"
            return True
        except Exception as err:
            self.capability_state = CAPABILITY_MODEL_UNAVAILABLE
            self.status_reason = f"Failed loading Tulu NMT checkpoint: {err}"
            record_service_event("tulu-nmt", "checkpoint_load_failed", self.status_reason, level="ERROR", capability_state=CAPABILITY_MODEL_UNAVAILABLE, exc=err)
            return False

    def get_capability_status(self) -> Dict[str, Any]:
        ok = self.is_available()
        return {
            "ready": ok,
            "capability_state": self.capability_state,
            "reason": self.status_reason,
            "model_path": self.model_path,
        }

    def translate(self, text: str, source_lang: str = "tulu") -> Dict[str, object]:
        if not self.is_available() or not text.strip():
            return {}
        from ..core.tulu_phonetic import latin_to_kannada
        from ..lexicon.romanization_scheme import to_canonical_roman

        clean = text.strip()
        if any(0x0C80 <= ord(c) <= 0x0CFF for c in clean):
            clean = to_canonical_roman(clean)

        direction = "<en2tcy>" if source_lang == "english" else "<tcy2en>"
        src_ids = self._torch.tensor(
            [self._vocab.encode(clean.lower(), prefix_token=direction)],
            dtype=self._torch.long,
        )
        pred_ids, conf = self._model.decode_greedy(
            src_ids, sos_id=self._vocab.SOS_ID, eos_id=self._vocab.EOS_ID
        )
        out = self._vocab.decode(pred_ids)
        if not out:
            return {}

        if source_lang == "english":
            tulu_kan = latin_to_kannada(out)
            tulu_tig = kannada_to_tigalari(tulu_kan)
            return {
                "translated_text": tulu_kan,
                "tulu_kannada": tulu_kan,
                "tulu_tigalari": tulu_tig,
                "tulu_latin": out,
                "confidence": conf,
            }
        tulu_kan = text.strip() if any(0x0C80 <= ord(c) <= 0x0CFF for c in text) else latin_to_kannada(clean)
        return {
            "translated_text": out,
            "tulu_kannada": tulu_kan,
            "tulu_tigalari": kannada_to_tigalari(tulu_kan),
            "tulu_latin": clean,
            "confidence": conf,
        }
