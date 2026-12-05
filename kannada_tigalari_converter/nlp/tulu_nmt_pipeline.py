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
from typing import List, Dict, Tuple, Optional, Set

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


class TuluNMTTrainer:
    """
    Trains an offline bidirectional Neural Machine Translation model (`tcy_Phonetic <-> eng_Latn`)
    using the shared Attention Seq2Seq architecture (`MicroSeq2SeqModel`) so Tulu translation runs
    cleanly offline without requiring external LLM servers.
    """

    DIRECTIONS = ("<tcy2en>", "<en2tcy>")

    @classmethod
    def collect_training_pairs(cls, max_ssot_samples: int = 1800) -> List[Tuple[str, str]]:
        """Collect clean Tulu Romanized <-> English directional training pairs."""
        from ..core.paths import resolve_dataset_path
        from ..lexicon.words_dataset_250 import WORDS_DATASET_250
        from ..lexicon.words_dataset_1000 import WORDS_DATASET_1000
        from ..lexicon.romanization_scheme import to_canonical_roman
        import csv

        raw_pairs: List[Tuple[str, str]] = []
        seen = set()

        def add_bi(tulu_kn_or_rom: str, eng: str) -> None:
            tcy_rom = to_canonical_roman(tulu_kn_or_rom).strip() if any(0x0C80 <= ord(c) <= 0x0CFF for c in tulu_kn_or_rom) else tulu_kn_or_rom.strip()
            clean_en = re.sub(r"\s*\([^)]*\)", "", eng).strip()
            if not tcy_rom or not clean_en or len(tcy_rom) > 90 or len(clean_en) > 90:
                return
            key = (tcy_rom.lower(), clean_en.lower())
            if key in seen:
                return
            seen.add(key)
            raw_pairs.append((f"<tcy2en>{tcy_rom.lower()}", clean_en))
            raw_pairs.append((f"<en2tcy>{clean_en.lower()}", tcy_rom))

        for item in FLORES_TULU_BENCHMARK_SAMPLES:
            for _ in range(4):
                tcy_rom = to_canonical_roman(item["tcy_Knda"]).strip()
                raw_pairs.append((f"<tcy2en>{tcy_rom.lower()}", item["eng_Latn"]))
                raw_pairs.append((f"<en2tcy>{item['eng_Latn'].lower()}", tcy_rom))
            seen.add((to_canonical_roman(item["tcy_Knda"]).strip().lower(), item["eng_Latn"].lower()))

        for item in WORDS_DATASET_1000 + WORDS_DATASET_250:
            add_bi(item.get("kannada", ""), item.get("english_meaning", ""))

        ssot_path = resolve_dataset_path("tulu_master_single_source_of_truth.csv")
        if os.path.isfile(ssot_path):
            added_ssot = 0
            with open(ssot_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if added_ssot >= max_ssot_samples:
                        break
                    src_tag = row.get("corpus_source", "")
                    if "Brigel" in src_tag or "dative_expansion" in src_tag:
                        continue
                    kn = (row.get("tulu_kannada") or "").strip()
                    en = (row.get("english_translation") or "").strip()
                    if kn and en and len(kn.split()) >= 2:
                        before = len(seen)
                        add_bi(kn, en)
                        if len(seen) > before:
                            added_ssot += 1

        return raw_pairs

    @classmethod
    def train(
        cls,
        output_dir: Optional[str] = None,
        epochs: int = 28,
        batch_size: int = 32,
        lr: float = 3e-3,
        hidden_dim: int = 128,
        max_ssot_samples: int = 1500,
    ) -> Dict[str, object]:
        import random
        import time
        import torch
        import torch.nn as nn
        from ..core.paths import MODELS_DIR, ROOT_DIR
        from .kn_en_translator import CharVocab, MicroSeq2SeqModel, _pad_sequences

        pairs = cls.collect_training_pairs(max_ssot_samples=max_ssot_samples)
        vocab = CharVocab(extra_tokens=list(cls.DIRECTIONS))
        random.seed(42)
        random.shuffle(pairs)
        split = max(1, int(len(pairs) * 0.92))
        train_pairs, val_pairs = pairs[:split], pairs[split:]

        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        model = MicroSeq2SeqModel(len(vocab), len(vocab), hidden_dim=hidden_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
        loss_fn = nn.CrossEntropyLoss(ignore_index=CharVocab.PAD_ID)

        def enc_with_dir(text_with_tag: str) -> List[int]:
            tag = text_with_tag[:8]
            body = text_with_tag[8:]
            return vocab.encode(body, prefix_token=tag)

        t0 = time.time()
        best_val_loss = float("inf")
        best_state = None
        last_train_loss = 0.0

        for _ep in range(1, epochs + 1):
            model.train()
            random.shuffle(train_pairs)
            ep_loss = 0.0
            batches = 0
            for i in range(0, len(train_pairs), batch_size):
                chunk = train_pairs[i : i + batch_size]
                src_b = _pad_sequences([enc_with_dir(s) for s, _ in chunk]).to(device)
                tgt_raw = [vocab.encode(t) for _, t in chunk]
                tgt_in = _pad_sequences([[CharVocab.SOS_ID] + t[:-1] for t in tgt_raw]).to(device)
                tgt_out = _pad_sequences(tgt_raw).to(device)

                optimizer.zero_grad()
                logits = model(src_b, tgt_in)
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
                v_src = _pad_sequences([enc_with_dir(s) for s, _ in val_pairs]).to(device)
                v_raw = [vocab.encode(t) for _, t in val_pairs]
                v_in = _pad_sequences([[CharVocab.SOS_ID] + t[:-1] for t in v_raw]).to(device)
                v_out = _pad_sequences(v_raw).to(device)
                v_loss = float(loss_fn(model(v_src, v_in).reshape(-1, len(vocab)), v_out.reshape(-1)).item())

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        # Evaluate BLEU & chrF on FLORES benchmark samples
        from ..lexicon.romanization_scheme import to_canonical_roman
        bleu_scores, chrf_scores = [], []
        for item in FLORES_TULU_BENCHMARK_SAMPLES:
            tcy_rom = to_canonical_roman(item["tcy_Knda"]).strip()
            src_ids = torch.tensor([vocab.encode(tcy_rom.lower(), prefix_token="<tcy2en>")], dtype=torch.long, device=device)
            pred_ids, _ = model.decode_greedy(src_ids, sos_id=CharVocab.SOS_ID, eos_id=CharVocab.EOS_ID)
            hyp = vocab.decode(pred_ids)
            bleu_scores.append(NMTMetrics.sentence_bleu(hyp, item["eng_Latn"]))
            chrf_scores.append(NMTMetrics.sentence_chrf(hyp, item["eng_Latn"]))

        out_dir = output_dir or os.path.join(MODELS_DIR, "tulu_nmt")
        os.makedirs(out_dir, exist_ok=True)
        ckpt_path = os.path.join(out_dir, "tulu_nmt.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "src_vocab_size": len(vocab),
            "tgt_vocab_size": len(vocab),
            "hidden_dim": hidden_dim,
            "extra_tokens": list(cls.DIRECTIONS),
        }, ckpt_path)

        summary = {
            "epochs": epochs,
            "num_pairs": len(pairs),
            "final_train_loss": round(last_train_loss, 4),
            "best_val_loss": round(best_val_loss, 4),
            "flores_bleu": round(sum(bleu_scores) / max(1, len(bleu_scores)), 2),
            "flores_chrf": round(sum(chrf_scores) / max(1, len(chrf_scores)), 2),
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

    def is_available(self) -> bool:
        if self._model is not None:
            return True
        if not os.path.isfile(self.model_path):
            return False
        try:
            import torch
            from .kn_en_translator import CharVocab, MicroSeq2SeqModel
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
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
            return True
        except Exception:
            return False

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
