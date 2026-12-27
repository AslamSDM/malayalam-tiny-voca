"""Whole loop at real speed without mic or speakers: feeds recorded speech in as if it were the mic."""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import talk
import numpy as np, soundfile as sf, librosa
P = argparse.ArgumentParser(); P.add_argument("--llm", default=talk.LLM); P.add_argument("--voice"); P.add_argument("--out", default="out/loop_test"); o = P.parse_args()
base = dict(text=False, llm=o.llm, voice=o.voice, pause=.7, speed=1., pitch=0., volume=.8, headphones=False)
args = argparse.Namespace(**base); spk = talk.Speaker(silent=True); brain = talk.Brain(args, spk); brain.ready.wait()
if brain.error: raise brain.error
rng = np.random.default_rng(0)
def user(text):
    w, _ = brain.speak(brain.voice, text, "Jahnavi", pitch_shift=-.2); return librosa.effects.trim(librosa.resample(w.numpy(), orig_sr=24000, target_sr=16000)*2, top_db=30)[0]   # no silent edges, so gaps below are true pauses
def feed(events):
    """events: list of audio arrays, seconds of silence, or 'reply' (stay quiet until the agent has finished)."""
    t = time.time()
    def out(x):
        nonlocal t
        x = np.concatenate([x, np.zeros(-len(x) % 512, np.float32)]).astype(np.float32) + rng.normal(0, .002, len(x)+(-len(x) % 512)).astype(np.float32)
        for i in range(0, len(x), 512):
            t = max(t + .032, time.time() - .1); time.sleep(max(0, t - time.time())); yield x[i:i+512]
    for e in events:
        if isinstance(e, np.ndarray): yield from out(e)
        elif e == "reply":
            yield from out(np.zeros(16000, np.float32))
            while brain.active or spk.busy(): yield from out(np.zeros(1024, np.float32))
        else: yield from out(np.zeros(int(e*16000), np.float32))
u = [user(x) for x in ["കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്?", "അവിടെ കാണാൻ എന്തൊക്കെ ഉണ്ട്?", "നാളെ എനിക്ക് ഒരു മീറ്റിംഗ് ഉണ്ട്,", "പക്ഷേ എനിക്ക് പോകാൻ തോന്നുന്നില്ല.", "മതി, നിർത്തൂ."]]
print("--- two normal turns"); talk.listen(feed([.5, u[0], "reply", .3, u[1], "reply"]), brain, spk, args); n = len(brain.turns); assert n == 2, n
print("--- pause mid-sentence: both halves must become one message"); brain.history.clear()
talk.listen(feed([.3, u[2], .5, u[3], "reply"]), brain, spk, args); assert len(brain.history) == 2 and "മീറ്റിംഗ്" in brain.history[0]["content"] and "പോകാൻ" in brain.history[0]["content"], brain.history; print("   history:", brain.history)
print("--- pauses of 0.35 to 0.6 s inside a sentence"); bad = 0
for gap in (.35, .45, .55, .6):
    brain.history.clear(); talk.listen(feed([.3, u[2], gap, u[3], "reply"]), brain, spk, args); ok = len(brain.history) == 2 and "പോകാൻ" in brain.history[0]["content"]; bad += not ok; print("   gap", gap, "ok" if ok else brain.history)
assert not bad
print("--- interruption (headphones)"); args.headphones = True; brain.history.clear(); k = brain.interrupts
talk.listen(feed([.3, u[1], 1.6, u[4], "reply"]), brain, spk, args); assert brain.interrupts == k + 1; print("   history:", brain.history)
print("--- noise only: must stay silent"); k = len(brain.history); talk.listen(feed([rng.normal(0, .02, 48000).astype(np.float32), 1.0]), brain, spk, args); assert len(brain.history) == k
Path(o.out).mkdir(parents=True, exist_ok=True); sf.write(f"{o.out}/agent.wav", np.concatenate(spk.log), 24000)
print("speech end -> voice ms:", [round(t["total"]*1000) for t in brain.turns])
