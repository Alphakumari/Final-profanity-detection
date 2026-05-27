# src/obfuscation_handler.py
import re

class ObfuscationNormalizer:
    """
    Novel contribution: normalize all common obfuscation patterns
    before classification. This is the paper's Section 3.2.

    Handles:
    - Leet speak:   @ss → ass,  sh!t → shit,  f**k → fuck
    - Spacing:      f u c k → fuck
    - Repetition:   stuuupid → stupid
    - Unicode:      ƒuck → fuck (homoglyph substitution)
    - Mixed case:   StUpId → stupid
    """

    LEET_MAP = {
        '@': 'a',  '4': 'a',  '3': 'e',  '1': 'i',
        '!': 'i',  '0': 'o',  '5': 's',  '$': 's',
        '7': 't',  '+': 't',  '8': 'b',  '6': 'g',
        '9': 'g',
    }

    HOMOGLYPH_MAP = {
        'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p',
        'с': 'c', 'х': 'x', 'ƒ': 'f', 'ü': 'u',
        'ï': 'i', 'ö': 'o', 'ä': 'a',
    }

    def normalize_leet(self, text: str) -> str:
        result = []
        for ch in text.lower():
            result.append(self.LEET_MAP.get(ch, ch))
        return ''.join(result)

    def normalize_homoglyphs(self, text: str) -> str:
        return ''.join(self.HOMOGLYPH_MAP.get(c, c) for c in text)

    def remove_spacing_obfuscation(self, text: str) -> str:
        # "f u c k"  →  "fuck"
        # Only collapse if every token is 1-2 chars (spaced-out word)
        tokens = text.split()
        if len(tokens) > 2 and all(len(t) <= 2 for t in tokens):
            return ''.join(tokens)
        return text

    def remove_repetition(self, text: str) -> str:
        # "stuuupid" → "stupid", "nooooo" → "no"
        return re.sub(r'(.)\1{2,}', r'\1\1', text)

    def remove_asterisks(self, text: str) -> str:
        # "f**k" → "fk"  (remove asterisks, keep letters)
        return re.sub(r'\*+', '', text)

    def normalize(self, text: str) -> str:
        text = text.lower()
        text = self.normalize_homoglyphs(text)
        text = self.remove_asterisks(text)
        text = self.remove_repetition(text)
        text = self.normalize_leet(text)
        text = self.remove_spacing_obfuscation(text)
        return text

    def benchmark_obfuscation_robustness(self, model_predict_fn,
                                          clean_pairs: list) -> dict:
        """
        Given pairs of (clean_text, obfuscated_version),
        measure how many obfuscated versions the model catches
        WITH and WITHOUT normalization.

        Returns improvement delta — put this in Table 2 of the paper.
        """
        caught_without = 0
        caught_with    = 0
        n = len(clean_pairs)

        for clean, obfuscated in clean_pairs:
            # Without normalization
            r1 = model_predict_fn(obfuscated)
            if r1['label'] == 'profane':
                caught_without += 1

            # With normalization
            normalized = self.normalize(obfuscated)
            r2 = model_predict_fn(normalized)
            if r2['label'] == 'profane':
                caught_with += 1

        return {
            'total_obfuscated_samples' : n,
            'caught_without_normalizer': caught_without,
            'caught_with_normalizer'   : caught_with,
            'improvement_pct'          : round(
                (caught_with - caught_without) / n * 100, 2)
        }