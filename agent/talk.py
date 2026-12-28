"""Realtime Malayalam voice agent, fully offline: mic -> Silero -> Bodhan -> Gemma -> Tiny Voca -> speakers.

  ./talk.sh                 speakers: the mic is ignored while the agent talks (so it can't hear itself)
  ./talk.sh --headphones    you can interrupt it by speaking
  ./talk.sh --text          type instead of talking
"""
import argparse, os, queue, re, sys, threading, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "agent"), str(ROOT / "src")]
import numpy as np

LLM = "mlx-community/gemma-4-e4b-it-4bit"
SYSTEM = ("You are a friendly, helpful Malayali on a phone call. Give a real, useful answer to what the user says. Never repeat "
          "the question back and never ask what they meant. Reply in simple, everyday spoken Malayalam, one or two short "
          "sentences, Malayalam script only: write English words in Malayalam script too. No emoji, lists or symbols.")
# Shows the style; small models copy examples better than they follow rules.
EXAMPLES = [{"role": r, "content": c} for r, c in (
    ("user", "ഇന്ന് വല്ലാത്ത ചൂടാണല്ലോ"), ("assistant", "ശരിയാ, നല്ല ചൂടുണ്ട്. ധാരാളം വെള്ളം കുടിക്കണേ, ഉച്ചയ്ക്ക് പുറത്തിറങ്ങണ്ട."),
    ("user", "ആലപ്പുഴയിൽ എന്താ കാണാനുള്ളത്"), ("assistant", "അവിടെ ഹൗസ് ബോട്ട് യാത്ര അടിപൊളിയാണ്. പിന്നെ ബീച്ചും ലൈറ്റ് ഹൗസും കാണാം."))]
BLOCK, MIC_RATE, OUT_RATE, EARLY = 512, 16000, 24000, 0.3


class Vad:
    def __init__(self):
        import onnxruntime as ort
        import importlib.util as u
        o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1
        path = Path(u.find_spec("silero_vad").submodule_search_locations[0]) / "data/silero_vad.onnx"
        self.s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"]); self.reset()

    def reset(self): self.h, self.ctx = np.zeros((2, 1, 128), np.float32), np.zeros(64, np.float32)

    def __call__(self, block):
        x = np.concatenate([self.ctx, block])[None]; self.ctx = block[-64:]
        p, self.h = self.s.run(None, {"input": x, "state": self.h, "sr": np.array(16000, np.int64)})
        return float(p[0, 0])


class Speaker:
    """Playback queue. `sink` replaces the sound card in tests."""
    def __init__(self, device=None, silent=False):
        self.lock, self.buf, self.last, self.first = threading.Lock(), np.zeros(0, np.float32), 0.0, None
        self.silent, self.log = silent, []
        if not silent:
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=OUT_RATE, channels=1, dtype="float32", blocksize=480, latency="low",
                                          device=device, callback=self._fill)
            self.stream.start()

    def _fill(self, out, n, *_):
        with self.lock: a, self.buf = self.buf[:n], self.buf[n:]
        out[:] = 0; out[:len(a), 0] = a
        if len(a): self.last = time.time()

    def play(self, wave):
        with self.lock: self.buf = np.concatenate([self.buf, wave]); self.first = self.first or time.time()
        self.log.append(wave)
        if self.silent: self.last = max(self.last, time.time()) + len(wave) / OUT_RATE

    def stop(self):
        with self.lock: self.buf = np.zeros(0, np.float32)
        if self.silent: self.last = 0.0

    def busy(self, tail=0.35):
        with self.lock: queued = len(self.buf) > 0 and not self.silent
        return queued or time.time() < self.last + tail


def speakable(text):
    """Only what the voice can say: Malayalam, digits and basic punctuation. Returns (text, dropped English words)."""
    latin = re.findall(r"[A-Za-z][A-Za-z'.-]*", text)
    text = re.sub(r"[^\u0d00-\u0d7f\u200c\u200d0-9.,?!:;\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip(), latin


class Brain:
    """STT, LLM and TTS on one thread, so MLX is never used from two threads."""
    def __init__(self, args, speaker):
        self.args, self.speaker, self.jobs, self.cancel = args, speaker, queue.Queue(), threading.Event()
        self.history, self.active, self.ready, self.error, self.turns, self.interrupts = [], False, threading.Event(), None, [], 0
        self.gate = threading.Event(); self.gate.set()   # open = the user has really stopped, so the voice may start
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, item, ended):
        self.cancel = threading.Event(); self.active = True; self.speaker.first = None; self.jobs.put((item, ended, self.cancel))

    def _load(self):
        import torch
        from bodhan import Bodhan
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler
        from tiny_voca.infer import load_model, speak_text
        torch.set_num_threads(4)
        self.stt = None if self.args.text else Bodhan()
        self.llm, self.tok = load(str(self.args.llm))
        self.gen, self.sampler, self.voice, self.speak = stream_generate, make_sampler(0.6, 0.9), load_model(self.args.voice), speak_text
        if self.stt: self.stt.transcribe(np.zeros(16000, np.float32))
        self.tts("ശരി."); list(self.reply_tokens([{"role": "user", "content": "ഹലോ"}], 4))

    def tts(self, text):
        w, _ = self.speak(self.voice, text, self.args.speaker, speed=self.args.speed, pitch_shift=self.args.pitch, peak=None)
        w = w.numpy(); return np.clip(w * min(self.args.volume / max(1e-3, float(np.abs(w).max())), 5), -1, 1).astype(np.float32)

    def reply_tokens(self, messages, limit=160):
        prompt = self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}] + EXAMPLES + messages,
                                              add_generation_prompt=True, enable_thinking=False)
        for r in self.gen(self.llm, self.tok, prompt, max_tokens=limit, sampler=self.sampler): yield r.text

    def hear(self, audio):
        """Bodhan takes 15 s at most, so cut long speech at its quietest point."""
        parts = []
        while len(audio) > 14 * MIC_RATE:
            win = audio[9 * MIC_RATE:14 * MIC_RATE]; n = len(win) // 1600
            cut = 9 * MIC_RATE + int(np.argmin((win[:n * 1600].reshape(n, 1600) ** 2).mean(1))) * 1600 + 800
            parts.append(audio[:cut]); audio = audio[cut:]
        return " ".join(filter(None, (self.stt.transcribe(p) for p in parts + [audio])))

    def _run(self):
        try: self._load()
        except BaseException as e: self.error = e
        self.ready.set()
        while not self.error:
            item, ended, cancel = self.jobs.get()
            try: self._turn(item, ended, cancel)
            except Exception as e: print(f"\n  [error: {type(e).__name__}: {e}]", flush=True)
            if self.jobs.empty(): self.active = False

    def _turn(self, item, ended, cancel):   # each turn has its own cancel flag, so an old one cannot revive
        t0 = time.time(); text = item if isinstance(item, str) else self.hear(item); stt = time.time() - t0
        if not text or not re.search(r"\w", text): return
        # The user went on talking before any answer was heard: treat both parts as one message.
        if self.history and self.history[-1]["role"] == "user": self.history[-1]["content"] += " " + text
        else: self.history.append({"role": "user", "content": text})
        if cancel.is_set(): return
        said, pending, t1, first_tok, tts0 = [], "", time.time(), None, None

        def say(sentence):
            nonlocal tts0
            clean, latin = speakable(sentence)
            if latin: print(f"\n  [skipped English: {' '.join(latin)}]", flush=True)
            if not re.search(r"[\u0d05-\u0d39\d]", clean): return
            a = time.time(); wave = self.tts(clean); tts0 = tts0 or time.time() - a
            while not said and not self.gate.wait(0.01) and not cancel.is_set(): pass
            if cancel.is_set(): return
            self.speaker.play(wave)
            if not said: print("" if isinstance(item, str) else f"\nYou:   {self.history[-1]['content']}\n", "Agent: ", sep="", end="")
            said.append(clean); print(clean, end=" ", flush=True)

        for piece in self.reply_tokens(self.history):
            first_tok = first_tok or time.time() - t1
            if cancel.is_set(): break
            pending += piece
            while m := re.search(r"[.?!।]+[\s\"']+|\n+", pending):
                say(pending[:m.end()]); pending = pending[m.end():]
        if pending.strip() and not cancel.is_set(): say(pending)
        if said:
            print()
            self.history.append({"role": "assistant", "content": " ".join(said)}); self.history = self.history[-12:]
            if self.history[0]["role"] == "assistant": self.history.pop(0)
            t = {"total": self.speaker.first - ended, "stt": stt, "llm": first_tok, "tts": tts0} if self.speaker.first else None
            if t:
                self.turns.append(t)
                print(f"  [you stopped -> voice starts: {t['total']*1000:.0f} ms | hearing {stt*1000:.0f}, LLM first word "
                      f"{first_tok*1000:.0f}, voice {tts0*1000:.0f}]", flush=True)


def listen(blocks, brain, speaker, args):
    """Cut speech into turns. `blocks` yields 32 ms mic blocks. After a short silence (EARLY) the answer is prepared in
    secret; it is spoken only after `--pause` seconds, and thrown away if the user goes on talking before that."""
    vad, pre, speech, talking, voiced, quiet, ended = Vad(), [], [], False, 0, 0, 0.0
    early, full = round(EARLY * MIC_RATE / BLOCK), round(args.pause * MIC_RATE / BLOCK)
    for b in blocks:
        if speaker.busy() and not args.headphones:      # it would hear itself
            pre, speech, talking, voiced, quiet = [], [], False, 0, 0; vad.reset(); brain.gate.set(); continue
        p = vad(b)
        if not talking:
            pre = (pre + [b])[-12:]; voiced = voiced + 1 if p > 0.5 else 0; quiet += 1
            if voiced: brain.gate.clear()                # maybe going on: wait before speaking
            elif quiet >= full: brain.gate.set()
            if voiced >= (6 if speaker.busy() else 3):   # harder to interrupt than to start
                talking, speech, quiet, ended = True, list(pre), 0, time.time()
                if brain.active or speaker.busy(): brain.cancel.set(); speaker.stop(); brain.interrupts += 1
            continue
        speech.append(b)
        if p > 0.35: quiet, ended = 0, time.time()
        else: quiet += 1
        if quiet >= early:
            brain.submit(np.concatenate(speech[:len(speech) - max(0, quiet - 6)]), ended); talking, pre, voiced = False, [], 0


def mic(device):
    import sounddevice as sd
    q = queue.Queue()
    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="float32", blocksize=BLOCK, device=device,
                        callback=lambda d, *_: q.put(d[:, 0].copy())):
        heard, start = False, time.time()
        while True:
            b = q.get()
            if not heard:
                heard = bool(np.abs(b).max() > 0)
                if not heard and time.time() - start > 4:
                    print("The mic is silent. Allow it in System Settings > Privacy & Security > Microphone, for the app "
                          "running this terminal, then restart it."); start = float("inf")
            yield b


def main():
    from tiny_voca.voices import VOICES
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--headphones", action="store_true"); a.add_argument("--text", action="store_true")
    a.add_argument("--llm", default=LLM, help=f"any MLX chat model: Hugging Face name or folder (default: {LLM})"); a.add_argument("--voice", help="voice file (default: the published one)"); a.add_argument("--speaker", default="Jahnavi", choices=list(VOICES), help="which voice speaks")
    a.add_argument("--pause", type=float, default=0.7, help="seconds of silence that end your turn")
    a.add_argument("--speed", type=float, default=1.0); a.add_argument("--pitch", type=float, default=0.0)
    a.add_argument("--volume", type=float, default=0.8); a.add_argument("--mic"); a.add_argument("--out")
    args = a.parse_args(); num = lambda d: int(d) if d and d.isdigit() else d
    print(f"Loading (LLM: {args.llm}). The first run downloads the models...", flush=True)
    speaker = Speaker(num(args.out)); brain = Brain(args, speaker); brain.ready.wait()
    if brain.error: raise brain.error
    if args.text:
        print("Type in Malayalam, empty line to quit.")
        while line := input("\nYou:   ").strip():
            brain.submit(line, time.time())
            while brain.active or speaker.busy(): time.sleep(0.05)
        return
    print("Ready. Speak Malayalam. Ctrl-C to stop.", flush=True)
    listen(mic(num(args.mic)), brain, speaker, args)


if __name__ == "__main__":
    try: main()
    except (KeyboardInterrupt, EOFError): print("\nBye."); os._exit(0)
