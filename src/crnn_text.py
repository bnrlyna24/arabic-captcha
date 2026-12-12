"""Text side of the CRNN attacker (pure Python, no torch needed).

Everything here is about WORDS: normalising them the same way ocr.py does,
turning them into CTC targets, decoding CTC output, and sampling training
words that are guaranteed NOT to be among the 500 test words.

Reading direction: the generator draws Arabic right-to-left, but a CNN scans
the image left-to-right. So targets are the REVERSED word (visual order) and
decode() reverses back. Do not remove those [::-1].
"""
import random
import re

_DIACRITICS = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_NON_LETTERS = re.compile("[^\u0621-\u064A]")

# Same folding as ocr.py (alef forms -> ا, ى -> ي, ة -> ه), plus ئ -> ي and ؤ -> و.
# If you do not add the last two to ocr.py, remove them here so both agree.
_FOLD = (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه"),
         ("ئ", "ي"), ("ؤ", "و"))


def normalize(text):
    s = _DIACRITICS.sub("", str(text))
    for a, b in _FOLD:
        s = s.replace(a, b)
    return _NON_LETTERS.sub("", s)


LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"  # the 28 base letters
_POOL = list(LETTERS) + ["ء"]
_WEIGHTS = [1.0] * len(LETTERS) + [0.3]      # ء is rare


def build_charset(*word_lists):
    """Sorted string of every character the model can output (blank excluded)."""
    chars = set(_POOL)
    for words in word_lists:
        for w in words:
            chars |= set(normalize(w))
    return "".join(sorted(chars))


def make_char2idx(charset):
    return {c: i + 1 for i, c in enumerate(charset)}  # 0 is the CTC blank


def encode(text, char2idx):
    """Normalised, reversed (visual order) word -> list of class ids."""
    return [char2idx[c] for c in normalize(text)[::-1] if c in char2idx]


def decode(ids, charset):
    """Greedy CTC decode of per-frame argmax ids -> logical-order word."""
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(charset[i - 1])
        prev = i
    return "".join(out)[::-1]


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_words(path):
    with open(path, encoding="utf-8") as f:
        return [w.strip() for w in f if w.strip()]


class WordSource:
    """Samples training words that never match a banned (test) word.

    banned_norm : normalised test words (the 500) -> never returned.
    real_words  : optional extra real words (e.g. data/train_words.txt).
    Otherwise words are random letter strings of length 3-6, which is enough
    for a CRNN (it learns letter shapes), with 'لا' injected sometimes because
    the font draws it as one ligature glyph that must decode to two letters.
    """

    def __init__(self, banned_norm, real_words=(), p_real=0.5, p_lam_alef=0.08):
        self.banned = set(banned_norm)
        self.real = [w for w in real_words
                     if 2 <= len(normalize(w)) <= 7 and normalize(w) not in self.banned]
        self.p_real = p_real if self.real else 0.0
        self.p_lam_alef = p_lam_alef

    def _pseudo(self, rng):
        n = rng.randint(3, 6)
        chars = rng.choices(_POOL, weights=_WEIGHTS, k=n)
        if rng.random() < self.p_lam_alef:
            i = rng.randrange(n - 1)
            chars[i:i + 2] = ["ل", "ا"]
        return "".join(chars)

    def sample(self, rng):
        while True:
            if rng.random() < self.p_real:
                w = rng.choice(self.real)
            else:
                w = self._pseudo(rng)
            if normalize(w) not in self.banned:
                return w
