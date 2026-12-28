"""Train the Manglish speller (src/tiny_voca/manglish.py) and build its word lists.

  .venv/bin/python training/manglish.py train 6000   # about 30 minutes on an Apple M4 Pro; run it again to resume
  .venv/bin/python training/manglish.py pack

Reads data/manglish/: train.tsv, valid.tsv and test.tsv of vrclc/Aksharantar-ml, dakshina-{train,valid,test}.tsv of
vrclc/dakshina-lexicons-ml (both on Hugging Face) and common.txt, the Malayalam list of hermitdave/FrequencyWords 2018.
"""
import collections, gzip, json, math, os, re, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tiny_voca.manglish import ASSETS, Speller, tidy
DATA, RUN = Path("data/manglish"), Path("runs/manglish")
MALAYALAM = re.compile(r"[\u0d02-\u0d7f]+")


def frequencies():
    counts = collections.Counter()
    for line in open(DATA / "common.txt", encoding="utf-8"):
        word, count = line.rsplit(" ", 1); word, count = tidy(word), int(count)
        if not MALAYALAM.fullmatch(word): continue
        # The list lost the joiners that made old-style chillu letters: അവന് there is nearly always അവൻ.
        if re.search(r"[^\u0d4d][നരലള]്$", word):
            counts[word[:-2] + dict(zip("നരലള", "ൻർൽൾ"))[word[-2]]] += count; count //= 10
        counts[word] += count
    return counts


def rows(name):
    for line in open(DATA / name, encoding="utf-8"):
        part = line.rstrip("\n").split("\t")
        if len(part) > 2 and MALAYALAM.fullmatch(tidy(part[0])) and re.fullmatch("[a-z]{1,30}", part[1].lower()): yield tidy(part[0]), part[1].lower(), part[2]


def pairs():
    common = frequencies()
    held = {n for f in ("test.tsv", "valid.tsv", "dakshina-test.tsv", "dakshina-valid.tsv") for n, _, _ in rows(f)} - {w for w, _ in common.most_common(3000)}
    return [(n, r, k * (1 + math.log1p(common[n]))) for f, k in (("train.tsv", 1), ("dakshina-train.tsv", 2)) for n, r, _ in rows(f) if n not in held and len(n) <= 32]


def train(steps, batch=512):
    data = pairs(); letters = sorted({c for n, _, _ in data for c in n}); index = {c: i + 1 for i, c in enumerate(letters)}
    weight = np.array([p[2] for p in data]); weight /= weight.sum(); print(len(data), "pairs", len(letters), "letters", flush=True)
    RUN.mkdir(parents=True, exist_ok=True); (RUN / "letters.json").write_text(json.dumps(letters, ensure_ascii=False))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0); model = Speller(len(letters)).to(device); start, total, began = 0, 0.0, time.time()
    optimizer = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.01); schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, steps, pct_start=0.05)
    if (RUN / "state.pt").exists():
        state = torch.load(RUN / "state.pt"); start = state["i"]
        model.load_state_dict(state["m"]); optimizer.load_state_dict(state["o"]); schedule.load_state_dict(state["s"])
    draw = np.random.default_rng(start)
    for i in range(start, steps):
        if i % 8 == 0 or i == start: pool = sorted((data[j] for j in draw.choice(len(data), batch * 8, p=weight)), key=lambda p: len(p[1])); order = draw.permutation(8)
        part = pool[order[i % 8] * batch:(order[i % 8] + 1) * batch]; length = max(4, max(len(r) for _, r, _ in part)); length += -length % 4
        x = torch.zeros(batch, length, dtype=torch.long)
        for k, (_, r, _) in enumerate(part): x[k, :len(r)] = torch.tensor([ord(c) - 96 for c in r])
        want = [torch.tensor([index[c] for c in n]) for n, _, _ in part]
        loss = F.ctc_loss(model(x.to(device)).transpose(0, 1).cpu(), torch.cat(want), torch.tensor([3 * len(r) for _, r, _ in part]), torch.tensor([len(w) for w in want]), zero_infinity=True)
        optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); schedule.step(); total += loss.item()
        if (i + 1) % 200 == 0:
            print(i + 1, f"loss {total / 200:.4f} {time.time() - began:.0f}s", flush=True); total = 0.0
            torch.save(dict(m=model.state_dict(), o=optimizer.state_dict(), s=schedule.state_dict(), i=i + 1), RUN / "state.tmp"); os.replace(RUN / "state.tmp", RUN / "state.pt")


def pack():
    ASSETS.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half().cpu().clone() for k, v in torch.load(RUN / "state.pt", map_location="cpu")["m"].items()}, ASSETS / "speller.pt")
    common = frequencies(); keep = {w: round(math.log1p(c), 1) for w, c in common.most_common(60000) if c >= 3}
    seen = collections.defaultdict(collections.Counter)
    for native, roman, votes in rows("dakshina-train.tsv"): seen[roman][native] += int(votes)
    # Only spellings that say something: people agreed on them, or the word is a common one.
    seen = {r: [w for w, v in c.most_common(3) if v > 1 or w in keep] for r, c in seen.items()}
    data = {"letters": json.loads((RUN / "letters.json").read_text()), "common": keep, "seen": {r: w for r, w in sorted(seen.items()) if w}}
    (ASSETS / "manglish.json.gz").write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(), 9, mtime=0))
    print({f.name: f.stat().st_size for f in ASSETS.iterdir()}, len(keep), "common", len(data["seen"]), "seen")


if __name__ == "__main__": pack() if sys.argv[1:] == ["pack"] else train(int(sys.argv[2]))
