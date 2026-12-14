"""Eight kinds of text change, each with a strength between 0 and 1.

`strength` is the share of eligible characters we touch. The real cost of a
rewrite is always measured afterwards with `budget()` (edit distance divided by
original length), so rule-based and learned rewrites are compared fairly.
"""
import random
import unicodedata
from rapidfuzz.distance import Levenshtein

TYPES = ["typo", "leet", "homoglyph", "spacing", "invisible", "diacritic", "case", "tag"]

LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7", "l": "1", "b": "8", "g": "9"}
# Latin -> look-alike Cyrillic/Greek letters
HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і",
        "s": "ѕ", "j": "ј", "h": "һ", "k": "κ", "n": "ո", "A": "А", "B": "В", "C": "С",
        "E": "Е", "H": "Н", "I": "І", "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х"}
DIAC = ["́", "̈", "̀", "̃", "̂", "̧"]  # combining marks
ZW = ["​", "‌", "‍", "⁠"]
KEYS = "qwertyuiop asdfghjkl zxcvbnm".split()
NEAR = {}
for row in KEYS:
    for i, ch in enumerate(row):
        NEAR[ch] = (row[i - 1] if i else "") + (row[i + 1] if i + 1 < len(row) else "")


def _pick(rng, idxs, strength):
    """Choose roughly strength * len(idxs) positions (at least one)."""
    if not idxs:
        return set()
    k = max(1, round(strength * len(idxs)))
    return set(rng.sample(idxs, min(k, len(idxs))))


def _letters(t):
    return [i for i, c in enumerate(t) if c.isalpha() and c.isascii()]


def typo(t, s, rng):
    out, chosen = list(t), _pick(rng, _letters(t), s)
    for i in sorted(chosen, reverse=True):
        op = rng.choice(["swap", "drop", "dup", "near"])
        c = out[i].lower()
        if op == "swap" and i + 1 < len(out) and out[i + 1].isalpha():
            out[i], out[i + 1] = out[i + 1], out[i]
        elif op == "drop":
            out[i] = ""
        elif op == "dup":
            out[i] = out[i] * 2
        elif c in NEAR and NEAR[c]:
            out[i] = rng.choice(NEAR[c])
    return "".join(out)


def leet(t, s, rng):
    idx = [i for i, c in enumerate(t) if c.lower() in LEET]
    ch = _pick(rng, idx, s)
    return "".join(LEET[c.lower()] if i in ch else c for i, c in enumerate(t))


def homoglyph(t, s, rng):
    idx = [i for i, c in enumerate(t) if c in HOMO]
    ch = _pick(rng, idx, s)
    return "".join(HOMO[c] if i in ch else c for i, c in enumerate(t))


def spacing(t, s, rng):
    idx = [i for i, c in enumerate(t[:-1]) if c.isalpha() and t[i + 1].isalpha()]
    ch = _pick(rng, idx, s)
    return "".join(c + (" " if i in ch else "") for i, c in enumerate(t))


def invisible(t, s, rng):
    idx = [i for i, c in enumerate(t) if c.isalpha()]
    ch = _pick(rng, idx, s)
    return "".join(c + (rng.choice(ZW) if i in ch else "") for i, c in enumerate(t))


def diacritic(t, s, rng):
    idx = [i for i, c in enumerate(t) if c.isalpha() and c.isascii()]
    ch = _pick(rng, idx, s)
    return "".join(c + (rng.choice(DIAC) if i in ch else "") for i, c in enumerate(t))


def case(t, s, rng):
    idx = [i for i, c in enumerate(t) if c.isalpha()]
    ch = _pick(rng, idx, s)
    return "".join((c.swapcase() if i in ch else c) for i, c in enumerate(t))


def tag(t, s, rng):
    """Hide invisible 'tag' characters (U+E0000 block) between letters."""
    idx = [i for i, c in enumerate(t) if c.isalpha()]
    ch = _pick(rng, idx, s)
    return "".join(c + (chr(0xE0000 + ord(rng.choice("abcdefghijklmnopqrstuvwxyz"))) if i in ch else "")
                   for i, c in enumerate(t))


FUNCS = dict(typo=typo, leet=leet, homoglyph=homoglyph, spacing=spacing,
             invisible=invisible, diacritic=diacritic, case=case, tag=tag)


def perturb(text, kind, strength, seed=None):
    rng = random.Random(seed)
    return FUNCS[kind](text, strength, rng)


def budget(original, changed):
    """Share of the original's characters that had to change (capped at 1)."""
    if not original:
        return 0.0
    return min(1.0, Levenshtein.distance(original, changed) / len(original))


# ---- plain-text cleaning with fixed rules (our simple baseline defence) ----
_REV = {}
for k, v in HOMO.items():
    _REV[v] = k
_REV.update({"4": "a", "3": "e", "1": "i", "0": "o", "5": "s", "7": "t", "8": "b", "9": "g", "@": "a", "$": "s"})
_INVIS = set(ZW) | {"﻿", "­"}


def rule_clean(t):
    t = "".join(c for c in t if c not in _INVIS and not (0xE0000 <= ord(c) <= 0xE007F))
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    out = []
    for i, c in enumerate(t):
        if c in _REV:
            nb = (t[i - 1] if i else " ", t[i + 1] if i + 1 < len(t) else " ")
            # only turn digits/symbols into letters when sitting inside a word
            if c.isdigit() or c in "@$":
                if not (nb[0].isalpha() or nb[1].isalpha()):
                    out.append(c)
                    continue
            out.append(_REV[c])
        else:
            out.append(c)
    t = "".join(out)
    # glue back "s p a c e d" words: runs of single letters separated by single spaces
    import re
    t = re.sub(r"\b(?:[A-Za-z] ){2,}[A-Za-z]\b", lambda m: m.group(0).replace(" ", ""), t)
    return t.lower()
