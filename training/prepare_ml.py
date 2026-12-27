"""Parquet -> packed features + phoneme durations, one split at a time.

  prepare_ml.py features FILE.parquet   # one shard -> work/shards/<name>/ (parallel-safe)
  prepare_ml.py join                    # shards -> data/ann/{train,validation,test}.jsonl

anchors / partition_duration / phone_durations are adapted from
DarvinX/multilingual-browser-tts (Apache-2.0).
"""
import collections, hashlib, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
import unicodedata
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
WORK, ANN = ROOT / "work", ROOT / "data/ann"


def config():
    from tiny_voca.config import Config
    return Config.from_dict(json.loads((ROOT / "training/config_ml.json").read_text()))


def one(job):
    import soundfile as sf, torch
    from tiny_voca.prepare import extract
    torch.set_num_threads(1)
    row, c = job, config()
    wave, sr = sf.read(io.BytesIO(row.pop("bytes")), dtype="float32")
    if sr != c.sample_rate: return row, None, f"rate {sr}"
    try: f = extract(wave, c)
    except ValueError as e: return row, None, str(e)
    return row, (np.round(np.clip(f["wave"].numpy(), -1, 1) * 32767).astype(np.int16), f["mel"].numpy().astype(np.float16), f["prosody"].numpy()), None


def features(path, workers):
    import pyarrow.parquet as pq
    path = Path(path); out = WORK / "shards" / path.stem
    if (out / "done").exists(): print("already", path.stem); return
    out.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(path)
    def jobs():
        for b in pf.iter_batches(batch_size=32):
            for r in b.to_pylist():
                a = r.pop("audio"); yield {"id": r["id"], "text": r["text"], "bytes": a["bytes"]}
    offset = bad = 0
    with ProcessPoolExecutor(workers) as ex, open(out / "rows.jsonl", "w") as rows, open(out / "wave.i16", "wb") as w, \
         open(out / "mel.f16", "wb") as m, open(out / "prosody.f32", "wb") as p:
        batch = []
        def flush():
            nonlocal offset, bad
            for row, arr, err in ex.map(one, batch, chunksize=4):
                if err: bad += 1; print("reject", row["id"], err); continue
                arr[0].tofile(w); arr[1].tofile(m); arr[2].tofile(p)
                rows.write(json.dumps({**row, "offset": offset, "frames": len(arr[2])}, ensure_ascii=False) + "\n"); offset += len(arr[2])
            batch.clear()
        for j in jobs():
            batch.append(j)
            if len(batch) == 128: flush()
        flush()
    (out / "done").write_text(str(offset)); print(path.stem, "frames", offset, "rejected", bad, flush=True)


def normal(t): return "".join(c for c in unicodedata.normalize("NFC", t).casefold() if unicodedata.category(c)[0] in "LMN")


def anchors(words, observed, duration):
    target, decoded = [normal(w) for w, _, _ in words], [normal(r["word"]) for r in observed]
    known = {}
    for s, o, n in SequenceMatcher(a=target, b=decoded, autojunk=False).get_matching_blocks():
        for i in range(n):
            r = observed[o + i]
            if 0 <= r["start"] <= r["end"] <= duration + .02: known[s + i] = (r["start"], r["end"])
    if len(known) < max(2, (len(words) + 1) // 2): raise ValueError("insufficient word anchors")
    pos = sorted(known); step = duration / len(words); x = [-1, *pos, len(words)]
    st = np.interp(np.arange(len(words)), x, [max(0, known[pos[0]][0] - step), *(known[i][0] for i in pos), duration])
    en = np.interp(np.arange(len(words)), x, [0, *(known[i][1] for i in pos), duration])
    return list(zip(st, np.maximum(st, en)))


def partition(phones, frames, vowels):
    w = np.array([1.45 if p in vowels else 1.0 for p in phones]); rest = frames - len(phones)
    if rest < 0: raise ValueError("word shorter than its phones")
    ends = np.rint(np.cumsum(w) * (rest / w.sum())).astype(int); ends[-1] = rest
    return (1 + np.diff(ends, prepend=0)).tolist()


def durations(symbols, words, spans, energy, fps, vowels):
    from tiny_voca.align import pause_carrier
    quiet = energy < max(float(energy.max()) - 4.6, -6.0); frames = len(energy)
    n = np.array([e - b for _, b, e in words]); speech = np.flatnonzero(~quiet)
    if not speech.size: raise ValueError("no speech energy")
    left = min(int(speech[0]), min(frames - 1, round(spans[0][0] * fps)), frames - int(n.sum()))
    right = max(int(speech[-1]) + 1, min(frames - 1, round(spans[-1][1] * fps)) + 1, left + int(n.sum()))
    if left < 0 or right > frames: raise ValueError("not enough frames")
    d = [0] * len(symbols); d[0], d[-1] = left, frames - right
    for i, (_, b, e) in enumerate(words[:-1]):
        nb = words[i + 1][1]; before, after = spans[i][1] * fps, spans[i + 1][0] * fps
        lo, hi = left + int(n[i]), right - int(n[i + 1:].sum())
        cut = int(np.clip(round((before + after) / 2), lo, hi)); ps = pe = cut
        if nb > e and hi > lo:
            a, z = max(lo, round(before), cut - 16), min(hi, round(after) + 1, cut + 16)
            q = np.flatnonzero(quiet[a:z]) + a
            for run in np.split(q, np.flatnonzero(np.diff(q) != 1) + 1):
                if len(run) >= 4 and len(run) > pe - ps: ps, pe = int(run[0]), int(run[-1]) + 1
            d[pause_carrier(symbols, range(e, nb))] = pe - ps
        d[b:e] = partition(symbols[b:e], ps - left, vowels); left = pe
    _, b, e = words[-1]; d[b:e] = partition(symbols[b:e], right - left, vowels)
    if sum(d) != frames or min(d) < 0: raise ValueError("durations do not cover frames")
    return d


def join():
    from tiny_voca import malayalam as ml
    from tiny_voca.text import frontend_fingerprint
    c = config(); fps = c.sample_rate / c.hop; ANN.mkdir(parents=True, exist_ok=True)
    audit = {}
    for line in open(ROOT / "data/ml20h/asr-audit.jsonl", encoding="utf-8"):
        r = json.loads(line); audit[r["id"]] = (r["words"], r["asr_cer"])
    front = frontend_fingerprint("ml-IN"); vowels = {ml.SYMBOLS[i] for i in ml.VOWEL_IDS}
    shards = sorted((WORK / "shards").glob("*/done"))
    if len(shards) < 13: print("WARNING: only", len(shards), "of 13 shards")
    ident = {"front": front, "acoustic": c.acoustic_fingerprint, "shards": [s.parent.name + s.read_text() for s in shards], "method": 1}
    ann = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    counts, why = collections.Counter(), collections.Counter(); out = {s: [] for s in ("train", "validation", "test")}
    for sh in shards:
        base = sh.parent; split = base.name.rsplit("-", 1)[0]
        pros = np.memmap(base / "prosody.f32", np.float32, "r").reshape(-1, 3)
        for line in open(base / "rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            try:
                ph, words = ml.encode(r["text"])
                if ph.unknown: raise ValueError("unknown word")
                en = np.array(pros[r["offset"]:r["offset"] + r["frames"], 2]); dur = r["frames"] / fps
                d = durations(ph.symbols, words, anchors(words, audit[r["id"]][0], dur), en, fps, vowels)
                if len(ph) > c.max_tokens or r["frames"] > c.max_frames: raise ValueError("too long")
            except (ValueError, KeyError) as e: why[str(e)[:40]] += 1; continue
            out[split].append({**r, "speaker": c.speakers[0], "text_hash": hashlib.sha256(r["text"].strip().encode()).hexdigest(),
                               "path": os.path.relpath(base, ANN), "acoustic": c.acoustic_fingerprint, "frontend": front, "annotation": ann,
                               "tokens": ph.ids, "stress": ph.stress, "durations": d})
    held = {r["text_hash"] for s in ("validation", "test") for r in out[s]}
    before = len(out["train"]); out["train"] = [r for r in out["train"] if r["text_hash"] not in held]
    for s, rows in out.items():
        counts[s] = len(rows); (ANN / f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (ANN / "annotations.json").write_text(json.dumps({"fingerprint": ann, "acoustic_root": ".", "identity": ident, "complete": True, "counts": counts}))
    print(dict(counts), "duplicates removed", before - counts["train"], "rejected", dict(why))
    print("train hours", round(sum(r["frames"] for r in out["train"]) / fps / 3600, 2))


if __name__ == "__main__":
    if sys.argv[1] == "features": features(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    else: join()
