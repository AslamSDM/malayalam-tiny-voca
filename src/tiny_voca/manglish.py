"""Manglish (Malayalam typed in English letters) -> Malayalam script.

A small network reads the letters of one word and scores spellings in Malayalam script (CTC). A beam search keeps the
best few, and words people often use win over rare ones. Common chat words and English words are listed by hand in
``words.tsv``. web/public/manglish.js does the same in the browser; web/test.mjs compares the two.
"""
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import re
import unicodedata

import torch
from torch import nn
import torch.nn.functional as F

ASSETS = Path(__file__).resolve().parent / "assets_ml" / "manglish"
LATIN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
BEAM, LETTERS, PRUNE = 10, 6, 0.001     # spellings kept, letters tried per step, and the least probable letter tried
COMMON, SEEN = 1.6, 1.5                 # weight of a word's frequency; bonus for a spelling that people wrote for this word
CHILLU = {"ന്\u200d": "ൻ", "ണ്\u200d": "ൺ", "ര്\u200d": "ർ", "ല്\u200d": "ൽ", "ള്\u200d": "ൾ"}


def tidy(text):
    """One way to write each word: modern chillu letters, no joiners."""
    text = unicodedata.normalize("NFC", text)
    for old, new in CHILLU.items():
        text = text.replace(old, new)
    return text.replace("ൻ്റ", "ന്റ").replace("\u200c", "").replace("\u200d", "")


class Speller(nn.Module):
    def __init__(self, letters, width=192, up=3):
        super().__init__()
        self.up = up
        self.emb = nn.Embedding(27, width)
        self.conv = nn.Conv1d(width, width * up, 5, padding=2)
        self.g1 = nn.GRU(width, width, bidirectional=True, batch_first=True)
        self.g2 = nn.GRU(2 * width, width, bidirectional=True, batch_first=True)
        self.d = nn.Dropout(0.1)
        self.out = nn.Linear(2 * width, letters + 1)

    def forward(self, x):
        """Letters [B, L] (a = 1) -> log probabilities [B, 3 L, 1 + Malayalam letters]; 0 is "nothing"."""
        e = self.emb(x)
        c = F.gelu(self.conv(e.transpose(1, 2)).transpose(1, 2))
        h = c.reshape(c.shape[0], -1, e.shape[2]) + e[:, :, None].expand(-1, -1, self.up, -1).reshape(c.shape[0], -1, e.shape[2])
        h = self.d(self.g1(self.d(h))[0])
        return self.out(self.d(h + self.g2(h)[0])).log_softmax(-1)


def add(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def beam(steps):
    """CTC prefix beam search: per-step log probabilities -> {letter ids: log probability}."""
    kept = {(): (0.0, -math.inf)}       # log probability of the prefix ending in "nothing" and in its last letter
    for step in steps:
        tried = [i for i in sorted(range(1, len(step)), key=lambda i: (-step[i], i))[:LETTERS] if step[i] > math.log(PRUNE)]
        fresh = {}
        for prefix, (blank, letter) in kept.items():
            b, l = fresh.get(prefix, (-math.inf, -math.inf))
            total = add(blank, letter)
            l = add(l, letter + step[prefix[-1]]) if prefix else l
            fresh[prefix] = (add(b, total + step[0]), l)
            for i in tried:
                longer = prefix + (i,)
                b, l = fresh.get(longer, (-math.inf, -math.inf))
                fresh[longer] = (b, add(l, (blank if prefix and prefix[-1] == i else total) + step[i]))
        kept = dict(sorted(fresh.items(), key=lambda item: (-add(*item[1]), item[0]))[:BEAM])
    return {prefix: add(*scores) for prefix, scores in kept.items()}


@lru_cache(1)
def load():
    data = json.loads(gzip.decompress((ASSETS / "manglish.json.gz").read_bytes()))
    hand = {}
    for line in (ASSETS / "words.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            roman, native = line.split("\t")
            hand.update({r: native for r in roman.split()})
    model = Speller(len(data["letters"]))
    model.load_state_dict({k: v.float() for k, v in torch.load(ASSETS / "speller.pt", map_location="cpu", weights_only=True).items()})
    return model.eval(), data["letters"], data["common"], data["seen"], hand


@lru_cache(20000)
def word(roman):
    key = re.sub("[^a-z]", "", roman.lower())
    model, letters, common, seen, hand = load()
    if key in hand:
        return hand[key]
    with torch.inference_mode():
        steps = model(torch.tensor([[ord(c) - 96 for c in key]]))[0].tolist()
    known = seen.get(key, ())
    scores = {"".join(letters[i - 1] for i in ids): score for ids, score in beam(steps).items() if ids}
    ranked = sorted(scores, key=lambda w: (-(scores[w] + COMMON * common.get(w, 0) + SEEN * (w in known)), w))
    return ranked[0] if ranked else roman


def convert(text):
    """Text with every word in English letters written in Malayalam script."""
    return LATIN.sub(lambda match: word(match[0]), text)
