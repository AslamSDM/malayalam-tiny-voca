"""Refine crude phoneme durations with Viterbi EM (two Gaussian states per phone).

Starts from prepare_ml.py's word-anchored durations; each phone may move at most
WINDOW frames from there. Pauses, spaces and utterance edges share a skippable
silence model. Rewrites data/ann/*.jsonl under a new annotation id.
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
from numba import njit
from scipy.fft import dct
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "src"))
from tiny_voca import malayalam as ml
ANN, WINDOW, SIL = ROOT / "data/ann", 30, 0
PHONE = {ml.SYMBOL_TO_ID[p]: 1 + 2 * i for i, p in enumerate(ml.PHONES)}
K = 1 + 2 * len(ml.PHONES)


@njit(cache=True)
def viterbi(E, model, optional, lo, hi):
    T, S = E.shape[0], len(model); NEG = -1e18
    D = np.full((T, S), NEG); B = np.zeros((T, S), np.int8)
    for s in range(S):
        if lo[s] <= 0: D[0, s] = E[0, model[s]]
        if not optional[s]: break
    for t in range(1, T):
        for s in range(S):
            if t < lo[s] or t >= hi[s]: continue
            best, step = D[t-1, s], 0
            if s >= 1 and D[t-1, s-1] > best: best, step = D[t-1, s-1], 1
            j = s - 2
            if s >= 2 and optional[s-1]:
                if D[t-1, j] > best: best, step = D[t-1, j], 2
            if best > NEG / 2: D[t, s] = best + E[t, model[s]]; B[t, s] = step
    s, best = S - 1, D[T-1, S-1]
    if optional[S-1] and D[T-1, S-2] > best: s, best = S - 2, D[T-1, S-2]
    path = np.empty(T, np.int64)
    for t in range(T-1, -1, -1): path[t] = s; s -= B[t, s]
    return path, best


class Bank:
    def __init__(self): self.maps = {}
    def feats(self, r):
        p = r["path"]
        if p not in self.maps:
            b = ANN / p; self.maps[p] = (np.memmap(b / "mel.f16", np.float16, "r").reshape(-1, 80), np.memmap(b / "prosody.f32", np.float32, "r").reshape(-1, 3))
        m, q = self.maps[p]; a, z = r["offset"], r["offset"] + r["frames"]
        c = dct(np.array(m[a:z], np.float32), axis=1, norm="ortho")[:, :14]
        return np.concatenate([c, np.gradient(c, axis=0), 2 * np.array(q[a:z, 1:2])], 1)


def states(r):
    """Adjacent skippable tokens are merged into one silence slot, held by the token that carried the pause."""
    model, opt, tok, lo, hi = [], [], [], [], []; end = np.cumsum(r["durations"]); start = end - r["durations"]; T = r["frames"]
    for i, t in enumerate(r["tokens"]):
        if t in PHONE:
            for k in (0, 1): model.append(PHONE[t] + k); opt.append(False); tok.append(i); lo.append(max(0, start[i] - WINDOW)); hi.append(min(T, end[i] + WINDOW))
        elif model and opt[-1]:
            if r["durations"][i] > r["durations"][tok[-1]]: tok[-1] = i
            hi[-1] = min(T, end[i] + WINDOW)
        else: model.append(SIL); opt.append(True); tok.append(i); lo.append(max(0, start[i] - WINDOW)); hi.append(min(T, end[i] + WINDOW))
    lo[0] = 0; hi[-1] = T
    if opt[-1]: hi[-2] = T
    return np.array(model), np.array(opt), np.array(tok), np.array(lo), np.array(hi)


def initial_path(r, st):
    model, _, tok, _, _ = st; lab = np.repeat(np.arange(len(r["tokens"])), r["durations"]); first = {}
    for s, i in enumerate(tok): first.setdefault(i, s)
    out = np.empty(r["frames"], np.int64); end = np.cumsum(r["durations"]); start = end - r["durations"]; cur = 0
    for t, i in enumerate(lab):
        if i in first: s = first[i]; cur = s + (r["tokens"][i] in PHONE and t >= (start[i] + end[i]) / 2)
        out[t] = cur
    return out


def fit(rows, bank, iters=8, log=print):
    data = [(bank.feats(r), states(r)) for r in rows]; paths = [initial_path(r, d[1]) for r, d in zip(rows, data)]
    dim = data[0][0].shape[1]; allx = np.concatenate([x for x, _ in data]); gm, gv = allx.mean(0), allx.var(0)
    for it in range(iters):
        n = np.zeros(K); s1 = np.zeros((K, dim)); s2 = np.zeros((K, dim))
        for (x, st), p in zip(data, paths):
            m = st[0][p]; np.add.at(n, m, 1); np.add.at(s1, m, x); np.add.at(s2, m, x * x)
        w = 20.0; mean = (s1 + w * gm) / (n + w)[:, None]; var = np.maximum((s2 + w * (gv + gm**2)) / (n + w)[:, None] - mean**2, .05 * gv)
        tot = fr = fail = 0
        for i, (x, st) in enumerate(data):
            p, sc = viterbi(score(x, mean, var), *st_args(st))
            if sc < -1e17: fail += 1; continue
            paths[i] = p; tot += sc; fr += len(p)
        log(f"iter {it} loglik/frame {tot / max(fr, 1):.3f} fail {fail}")
    return mean, var


def st_args(st): return st[0], st[1], st[3], st[4]
def score(x, mean, var):
    iv = 1 / var; return -.5 * ((x * x) @ iv.T - 2 * x @ (mean * iv).T + (mean**2 * iv).sum(1) + np.log(var).sum(1)) .astype(np.float64)


def apply(r, bank, mean, var):
    st = states(r); p, sc = viterbi(score(bank.feats(r), mean, var), *st_args(st))
    if sc < -1e17: return None
    d = np.bincount(st[2][p], minlength=len(r["tokens"])).tolist()
    assert sum(d) == r["frames"] and all(d[i] >= 2 for i, t in enumerate(r["tokens"]) if t in PHONE)
    return d


VL = {ml.SYMBOL_TO_ID[p] for p in ("k", "p", "t", "s", "tː", "kː", "pː", "ɕ", "ʂ", "c", "ʈ", "ʈʈ")}
def report(rows, bank, name):
    a, b = [], []
    for r in rows:
        lab = np.repeat(r["tokens"], r["durations"]); v = bank.feats(r)[:, -1] / 2
        a.append(v[np.isin(lab, list(ml.VOWEL_IDS))]); b.append(v[np.isin(lab, list(VL))])
    print(f"{name}: voiced share vowels {np.concatenate(a).mean():.3f}, voiceless consonants {np.concatenate(b).mean():.3f}", flush=True)


if __name__ == "__main__":
    t0 = time.time(); meta = json.loads((ANN / "annotations.json").read_text()); bank = Bank()
    if "refined" in meta: raise SystemExit("already refined; rerun prepare_ml.py join first")
    R = {s: [json.loads(l) for l in open(ANN / f"{s}.jsonl", encoding="utf-8")] for s in ("train", "validation", "test")}
    pool = R["train"]; sub = [pool[i] for i in np.random.default_rng(0).permutation(len(pool))[:1500]]
    report(R["test"], bank, "test before"); mean, var = fit(sub, bank)
    new = hashlib.sha256((meta["fingerprint"] + "viterbi-em-1").encode()).hexdigest()
    for s, rows in R.items():
        keep = []
        for r in rows:
            d = apply(r, bank, mean, var)
            if d is not None: keep.append({**r, "durations": d, "annotation": new})
        print(s, len(rows), "->", len(keep), round(time.time() - t0), "s", flush=True); R[s] = keep
        (ANN / f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    report(R["test"], bank, "test after")
    meta.update(fingerprint=new, refined="viterbi-em-1"); (ANN / "annotations.json").write_text(json.dumps(meta))
