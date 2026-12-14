#!/usr/bin/env python3
"""
Unit tests for the Tulu Custom Phonetic Codec & Discrete Symbol Engine.
Verifies:
1. Zero Microsoft Uniscribe / OS-shaping dependency.
2. Complete 1-byte discrete symbol coverage (0 - 255).
3. Reversible round-tripping for supported Kannada, Tigalari Unicode 16.0, and Roman symbols.
4. Compact serialization and >= 2.0x memory compression vs raw UTF-8.
"""

import unittest
import numpy as np
import os
import sys

from kannada_tigalari_converter.core.tulu_phonetic_codec import (
    TuluPhoneticCodec,
    TuluSymbol,
    CODE_TO_NAME,
    encode_to_custom_code,
    decode_from_custom_code,
)
from kannada_tigalari_converter.core.transliterator import transliterate
from kannada_tigalari_converter.core.kannada_tigalari import kannada_to_tigalari, tigalari_to_kannada


class TestTuluPhoneticCodec(unittest.TestCase):
    def test_symbol_table_uniqueness_and_byte_fit(self):
        """Ensure all discrete symbol IDs are strictly unique and fit into a single uint8 byte (0-255)."""
        attrs = [a for a in dir(TuluSymbol) if not a.startswith("_") and isinstance(getattr(TuluSymbol, a), int)]
        ids = [getattr(TuluSymbol, a) for a in attrs]
        self.assertEqual(len(ids), len(set(ids)), "Symbol IDs must be strictly unique!")
        for code in ids:
            self.assertGreaterEqual(code, 0, f"Code {code} must be non-negative")
            self.assertLessEqual(code, 255, f"Code {code} must fit in uint8 (0-255)")

    def test_special_tokens(self):
        """Verify core control tokens."""
        self.assertEqual(TuluSymbol.PAD, 0)
        self.assertEqual(TuluSymbol.UNK, 1)
        self.assertEqual(TuluSymbol.BOS, 2)
        self.assertEqual(TuluSymbol.EOS, 3)
        self.assertEqual(TuluSymbol.SPACE, 4)
        self.assertEqual(TuluSymbol.NEWLINE, 5)

    def test_kannada_codec_roundtrip(self):
        """Verify standard Kannada words round-trip through custom discrete IDs on supported symbols."""
        test_words = [
            "ನಮಸ್ಕಾರ",
            "ಸೊಲ್ಮೆಲು",
            "ಯಾನ್",
            "ಇಲ್ಲಗ್",
            "ಬರ್ಪೆ",
            "ತುಳುನಾಡ್",
            "ಪೊರ್ಲು",
            "ಮಲ್ಲ",
            "ಕೆಲಸ",
            "ಊರು",
        ]
        for word in test_words:
            codes = TuluPhoneticCodec.encode(word)
            self.assertIsInstance(codes, list)
            self.assertTrue(len(codes) > 0)
            decoded = TuluPhoneticCodec.decode(codes, target_format="kannada")
            self.assertEqual(decoded, word, f"Failed round-trip for Kannada word '{word}'")

    def test_tulu_open_e_phonetics(self):
        """Verify Tulu open-e (Kannada ೆ್ / Baraha 'ae') maps to discrete Tulu open-e ID."""
        # Word 'kode' (yesterday) in Tulu orthography
        tulu_word = "ಕೋಡೆ್"
        codes = TuluPhoneticCodec.encode(tulu_word)
        # Should contain MATRA_TULU_AE (43)
        self.assertIn(TuluSymbol.MATRA_TULU_AE, codes)
        decoded = TuluPhoneticCodec.decode(codes, target_format="kannada")
        self.assertEqual(decoded, tulu_word)

        # Standalone open-e vowel
        vowel_open_e = "ಎ್"
        codes_v = TuluPhoneticCodec.encode(vowel_open_e)
        self.assertEqual(codes_v, [TuluSymbol.VOWEL_TULU_AE])
        self.assertEqual(TuluPhoneticCodec.decode(codes_v, target_format="kannada"), vowel_open_e)

    def test_roman_ascii_encoding(self):
        """Verify Roman ASCII phonetic input can be encoded into identical discrete IDs."""
        kannada_word = "ಸೊಲ್ಮೆಲು"
        roman_word = "solmelu"
        codes_kn = TuluPhoneticCodec.encode(kannada_word)
        codes_ro = TuluPhoneticCodec.encode(roman_word)
        self.assertEqual(codes_kn, codes_ro, "Kannada and Roman representations of 'solmelu' must produce identical discrete IDs")

    def test_tigalari_unicode_16_decoding(self):
        """Verify decoding custom IDs produces valid Unicode 16.0 Tigalari codepoints (U+11380 - U+113FF)."""
        phrase = "ಯಾನ್ ಇಲ್ಲಗ್ ಬರ್ಪೆ"
        codes = TuluPhoneticCodec.encode(phrase)
        tigalari_out = TuluPhoneticCodec.decode(codes, target_format="tigalari")
        self.assertTrue(len(tigalari_out) > 0)

        # Inspect codepoints: each non-space character must be in Tigalari Unicode block
        for ch in tigalari_out:
            if ch in (" ", "\n", "\t"):
                continue
            cp = ord(ch)
            self.assertTrue(
                0x11380 <= cp <= 0x113FF,
                f"Character {ch} (U+{cp:04X}) is not in Tigalari Unicode 16.0 block!"
            )

    def test_byte_serialization_and_deserialization(self):
        """Verify 1-byte binary packing with zero serialization overhead."""
        phrase = "ತುಳು ಭಾರತದ ಪ್ರಾಚೀನ ದ್ರಾವಿಡ ಭಾಷೆ"
        codes = TuluPhoneticCodec.encode(phrase)
        packed_bytes = TuluPhoneticCodec.to_bytes(codes)

        self.assertIsInstance(packed_bytes, bytes)
        self.assertEqual(len(packed_bytes), len(codes), "Each symbol must consume exactly 1 byte")

        restored_codes = TuluPhoneticCodec.from_bytes(packed_bytes)
        self.assertEqual(restored_codes, codes)

        decoded = TuluPhoneticCodec.decode(restored_codes, target_format="kannada")
        self.assertEqual(decoded, phrase)

    def test_compression_ratio_efficiency(self):
        """Verify memory compression ratio is at least 2.0x vs standard multi-byte UTF-8."""
        sample_sentence = "ಯಾನ್ ಬೊಕ್ಕ ಈ ಒಟ್ಟಿಗೆ ತುಳು ಕಲ್ಪುಗ, ಇನಿ ಪೊಸ ಪಾಠ ಉಂಡು."
        ratio = TuluPhoneticCodec.compression_ratio(sample_sentence)
        self.assertGreaterEqual(ratio, 2.0, f"Expected >= 2.0x compression ratio, got {ratio}x")

    def test_numpy_compatibility(self):
        """Verify compatibility with numpy arrays for direct integration with embedding/model layers."""
        phrase = "ಕುಡ್ಲ"
        codes = TuluPhoneticCodec.encode(phrase)
        arr = np.array(codes, dtype=np.uint8)

        decoded = decode_from_custom_code(arr, target_format="kannada")
        self.assertEqual(decoded, phrase)

    def test_transliterator_integration(self):
        """Verify integration with core transliterate() function via 'custom_code' target and source."""
        # To custom code string
        res = transliterate("solmelu", to_script="custom_code")
        expected_ids = "84 40 78 102 74 37 78 33"
        self.assertEqual(res, expected_ids)

        # From custom code string to Kannada
        kn = transliterate(expected_ids, from_script="custom_code", to_script="kannada")
        self.assertEqual(kn, "ಸೊಲ್ಮೆಲು")

        # From custom code string to Tigalari (must match canonical Unicode 16.0 converter)
        tig = transliterate(expected_ids, from_script="custom_code", to_script="tigalari")
        self.assertEqual(tig, kannada_to_tigalari("ಸೊಲ್ಮೆಲು"))
        self.assertEqual(tig, "𑎱𑏆𑎭𑏐𑎪𑏁𑎭𑎻")

    def test_convenience_functions(self):
        """Verify encode_to_custom_code and decode_from_custom_code shortcuts."""
        c = encode_to_custom_code("ಬಲೆ")
        d = decode_from_custom_code(c, "kannada")
        self.assertEqual(d, "ಬಲೆ")

    def test_roman_decoding_inherent_a_and_punctuation(self):
        """Verify Roman decoding emits inherent 'a' properly and punctuation round-trips in Tigalari."""
        self.assertEqual(decode_from_custom_code(encode_to_custom_code("ಬಲೆ"), "roman"), "bale")
        self.assertEqual(decode_from_custom_code(encode_to_custom_code("ಕಮಲ"), "roman"), "kamala")
        self.assertEqual(decode_from_custom_code(encode_to_custom_code("ಕೋಡೆ್"), "roman"), "kODae")

        sent = "ಯಾನ್, ಇಲ್ಲಗ್ ಬರ್ಪೆ!"
        tig = decode_from_custom_code(encode_to_custom_code(sent), "tigalari")
        self.assertEqual(tig, kannada_to_tigalari(sent))
        rt = decode_from_custom_code(encode_to_custom_code(tig), "kannada")
        self.assertEqual(rt, sent)

    def test_250_words_exact_codec_equivalence(self):
        """Ensure TuluPhoneticCodec matches canonical Unicode 16.0 converter across all 250 benchmark words."""
        from kannada_tigalari_converter.lexicon.words_dataset_250 import WORDS_DATASET_250
        for item in WORDS_DATASET_250:
            kn = item["kannada"]
            ref_tig = kannada_to_tigalari(kn)
            kn_codes = TuluPhoneticCodec.encode(kn)
            tig_codes = TuluPhoneticCodec.encode(ref_tig)
            self.assertEqual(kn_codes, tig_codes, f"Code mismatch between KN and Tigalari for {kn}")
            self.assertEqual(TuluPhoneticCodec.decode(kn_codes, "tigalari"), ref_tig)
            self.assertEqual(TuluPhoneticCodec.decode(tig_codes, "kannada"), kn)

    def test_ktsa_tulu_half_u(self):
        """Verify KTSA proposed Tulu Half-U (U+113CB, Kannada ು್)."""
        text = "ಉಂಡು್"
        codes = TuluPhoneticCodec.encode(text)
        self.assertIn(TuluSymbol.TULU_HALF_U, codes)

        tig = TuluPhoneticCodec.decode(codes, target_format="tigalari")
        self.assertIn("\U000113CB", tig)

        kn = TuluPhoneticCodec.decode(TuluPhoneticCodec.encode(tig), target_format="kannada")
        self.assertEqual(kn, text)

    def test_ktsa_tulu_numerals(self):
        """Verify KTSA proposed Tulu digits (U+113F0 - U+113F9) and ASCII digit passthrough."""
        kannada_digits = "೦೧೨೩೪೫೬೭೮೯"
        codes = TuluPhoneticCodec.encode(kannada_digits)
        self.assertEqual(codes, [TuluSymbol.KANNADA_DIGIT_0 + i for i in range(10)])

        tig_digits = TuluPhoneticCodec.decode(codes, target_format="tigalari")
        expected_tig = "".join(chr(0x113F0 + i) for i in range(10))
        self.assertEqual(tig_digits, expected_tig)
        self.assertEqual(TuluPhoneticCodec.decode(codes, target_format="kannada"), kannada_digits)

        # ASCII digits remain ASCII across Kannada and Tigalari
        self.assertEqual(TuluPhoneticCodec.decode(TuluPhoneticCodec.encode("2026"), "tigalari"), "2026")

        # Check transliterator module
        trans_tig = kannada_to_tigalari(kannada_digits)
        self.assertEqual(trans_tig, expected_tig)
        rt_kn = tigalari_to_kannada(trans_tig)
        self.assertEqual(rt_kn, kannada_digits)

    def test_unicode_16_repha_gemination_pluta_and_font_cmap(self):
        """Verify Unicode 16.0 extensions (Repha, Gemination, Pluta, Pushpika) and patched font cmap."""
        for sym, cp_char in (
            (TuluSymbol.REPHA, "\U000113D1"),
            (TuluSymbol.GEMINATION_MARK, "\U000113D2"),
            (TuluSymbol.PLUTA, "\U000113D3"),
            (TuluSymbol.OM_PUSHPIKA, "\U000113D7"),
            (TuluSymbol.SHRII_PUSHPIKA, "\U000113D8"),
        ):
            codes = TuluPhoneticCodec.encode(cp_char)
            self.assertEqual(codes, [sym])
            self.assertEqual(TuluPhoneticCodec.decode(codes, "tigalari"), cp_char)

        font_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "src", "web", "fonts", "Mallige_Unicode_v2.ttf",
        )
        if os.path.isfile(font_path):
            try:
                from fontTools.ttLib import TTFont
            except ImportError:
                self.skipTest("fonttools is not installed")
            cmap = TTFont(font_path).getBestCmap()
            for required_cp in (0x113CB, 0x113D2, 0x113D3, 0x113FA, 0x113FB, *range(0x113F0, 0x113FA)):
                self.assertIn(required_cp, cmap, f"U+{required_cp:04X} missing in patched font cmap")


if __name__ == "__main__":
    unittest.main()
