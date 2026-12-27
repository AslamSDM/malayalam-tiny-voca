"""Load every prepared clip once, so that a bad file shows up before training."""
import json, sys, time
sys.path.insert(0, "src")
from tiny_voca.config import Config
from tiny_voca.data import AnnotatedDataset
c = Config.from_dict(json.load(open("training/config_ml.json"))); t = time.time()
for s in ("train", "validation", "test"):
    d = AnnotatedDataset(f"data/ann/{s}.jsonl", c, cache=False, voiced_vowels=True)
    for i in range(len(d)): d[i]
    print(s, len(d), "all load,", len(d._packed), "files", round(time.time() - t), "s", flush=True)
