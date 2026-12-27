"""ml-IN front end: one eSpeak NG call per word, cached on disk.

Words are phonemized in isolation on purpose. In running text eSpeak voices
word-initial stops (പുഴ -> b u r. ɐ), which merges പ with ബ, ക with ഗ and so on.

Latin-script words are not supported yet. Their phones are reserved in the
inventory so a later Malayalam + English stage keeps the same vocabulary size.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import unicodedata

from .text import (BOS, EOS, PHONES as EN_PHONES, PUNCTUATION, SP, SPECIALS, STRESS_MARKS, UNK,
                   NothingToPronounce, Phonemized, espeak_executable, normalize_text)

VERSION = 1
ASSETS = Path(os.environ.get("ML_ASSETS", Path(__file__).resolve().parent / "assets_ml"))
ML_PHONES = tuple(json.loads((ASSETS / "phones.json").read_text(encoding="utf-8"))) if (ASSETS / "phones.json").exists() else ()
PHONES = ML_PHONES + tuple(p for p in EN_PHONES if p not in ML_PHONES)
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES if p[0] in "aɑɐɒæəɘɚɛɜeɤɪiɨᵻɯoɔøɵœʊuʉʌy")
_PART = re.compile(r"\w", re.UNICODE)
_cache = {}


def identity():
    return {"language": "ml-IN", "phonemizer": "espeak-ng", "voice": "ml", "per_word": True,
            "version": VERSION, "symbols": list(SYMBOLS)}


def parse(line):
    """One line of eSpeak output -> ((phone, stress), ...)."""
    units = []
    for unit in re.split(r"[_\s]+", line):
        stress = 0
        for mark, level in STRESS_MARKS.items():
            if mark in unit:
                stress, unit = stress or level, unit.replace(mark, "")
        unit = "".join(c for c in unit if unicodedata.category(c) != "Cf")
        if unit:
            units.append((unit, stress))
    return tuple(units)


def raw_words(words):
    """eSpeak units per word. One clause per word gives the same phones as separate calls."""
    out = subprocess.run([espeak_executable(), "-q", "--ipa", "--sep=_", "-v", "ml", "--stdin"], input=".\n".join(words) + ".\n",
                         text=True, capture_output=True, check=True, timeout=60,
                         close_fds=False).stdout    # lets macOS use posix_spawn; a fork is slow next to a large language model
    lines = [x for x in out.split("\n") if x.strip()]
    if len(lines) != len(words):
        if len(words) == 1:
            return [parse(" ".join(lines))]
        half = len(words) // 2
        return raw_words(words[:half]) + raw_words(words[half:])
    return [parse(x) for x in lines]


def load_words(words):
    """Fill the cache for all ``words`` with at most one eSpeak call."""
    if not _cache and (ASSETS / "lexicon.json").exists():
        _cache.update({w: tuple(map(tuple, u)) for w, u in json.loads((ASSETS / "lexicon.json").read_text(encoding="utf-8")).items()})
    new = [w for w in dict.fromkeys(words) if w not in _cache]
    if new:
        _cache.update(zip(new, raw_words(new)))


def word_phones(word):
    load_words([word])
    return _cache[word]


def segments(text):
    """Yield (is_punctuation, piece). Joiners and vowel signs stay in the word."""
    word = ""
    for char in normalize_text(unicodedata.normalize("NFC", text)).replace("-", " "):
        if _PART.match(char) or unicodedata.category(char)[0] == "M" or char in "\u200c\u200d":
            word += char
            continue
        if word:
            yield False, word
            word = ""
        if char in PUNCTUATION:
            yield True, char
    if word:
        yield False, word


def encode(text):
    """Returns (Phonemized, [(word, first token, end token)])."""
    labels, stress, words, unknown = [BOS], [0], [], []
    pieces = list(segments(text))
    load_words([w for mark, w in pieces if not mark and not re.search(r"[A-Za-z]", w)])
    for mark, piece in pieces:
        if mark:
            labels.append(piece); stress.append(0)
            continue
        if len(labels) > 1 and labels[-1] not in PUNCTUATION:
            labels.append(SP); stress.append(0)
        start = len(labels)
        units = () if re.search(r"[A-Za-z]", piece) else word_phones(piece)
        if not units or any(p not in SYMBOL_TO_ID for p, _ in units):
            unknown.append(piece)
            units = ((UNK, 0),)
        labels += [p for p, _ in units]; stress += [s for _, s in units]
        words.append((piece, start, len(labels)))
    if not words:
        raise NothingToPronounce("no Malayalam word in the text")
    labels.append(EOS); stress.append(0)
    return Phonemized(tuple(labels), tuple(SYMBOL_TO_ID[x] for x in labels), tuple(stress), tuple(unknown)), words


def phonemize(text):
    return encode(text)[0]


def sentences(text):
    return [p for p in re.split(r"(?<=[.!?…।])\s+", text.strip()) if any(c.isalnum() for c in p)]
