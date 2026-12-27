"""Bodhan Indic-Transcribe Flex speech-to-text on Apple Silicon, forced to one language.

Python port of the runtime in Muesli (https://github.com/Muesli-HQ/muesli, MIT, see NOTICE)."""
import json, os, warnings
from pathlib import Path
import numpy as np
import mlx.core as mx
warnings.filterwarnings("ignore")
import logging; logging.getLogger("coremltools").setLevel(logging.ERROR)
import coremltools as ct

REPO, REVISION = "Muesli-HQ/indic-transcribe-flex-coreml", "226cf58626c3718fd9c2849e7ad6f522ecc432d6"
FILES = ["native-assets/*", "variants/int8/encoder.mlpackage/**", "variants/mlx-decoder-int8/decoder.safetensors", "*License.md", "NOTICE.md"]
FRAMES = 1501  # all audio is padded to 15 s


def model_folder():
    """$BODHAN_DIR, or the public model from Hugging Face (about 1.3 GB, once)."""
    if os.environ.get("BODHAN_DIR"): return Path(os.environ["BODHAN_DIR"])
    from huggingface_hub import snapshot_download
    try: return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES, local_files_only=True))
    except FileNotFoundError: return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES))


class Bodhan:
    def __init__(self, root=None):
        root = Path(root or model_folder())
        self.tok = json.loads((root / "native-assets/tokenizer.json").read_text())
        const = np.fromfile(root / "native-assets/frontend.bin", "<f4")
        self.window, self.filters = const[:400], const[400:].reshape(128, 257)
        fast = root / f"variants/int8-ane/encoder_{FRAMES}.mlmodelc"   # optional Neural Engine build, not in the public model
        if fast.exists(): self.encoder = ct.models.CompiledMLModel(str(fast), compute_units=ct.ComputeUnit.CPU_AND_NE)
        else: self.encoder = ct.models.MLModel(str(root / "variants/int8/encoder.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        self.w = mx.load(str(root / "variants/mlx-decoder-int8/decoder.safetensors"))
        mx.eval(list(self.w.values()))

    def features(self, audio):
        if len(audio) < 16000:
            pad = np.zeros(16000, np.float32); o = round((16000 - len(audio)) / 2); pad[o:o + len(audio)] = audio; audio = pad
        n = len(audio) // 160 + 1
        emph = np.concatenate([audio[:1], audio[1:] - 0.97 * audio[:-1]])
        idx = np.abs(np.arange(n)[:, None] * 160 + np.arange(400)[None] - 200)
        idx = np.where(idx >= len(audio), 2 * len(audio) - 2 - idx, idx)
        frames = np.zeros((n, 512), np.float32); frames[:, 56:456] = emph[idx] * self.window
        # vDSP's real FFT convention does not apply here: Muesli uses a complex FFT, same scale as numpy.
        power = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32) ** 2
        mel = np.log(self.filters @ power.T + 2.0 ** -24)
        mel -= mel.mean(1, keepdims=True)
        return (mel / (np.sqrt((mel ** 2).sum(1, keepdims=True) / (n - 1)) + 1e-5)).astype(np.float32)

    def _lin(self, x, p):
        w = self.w
        return mx.quantized_matmul(x, w[p + ".weight"], scales=w[p + ".scales"], biases=w[p + ".biases"],
                                   transpose=True, group_size=64, bits=8) + w[p + ".bias"]

    def _norm(self, x, p): return mx.fast.layer_norm(x, self.w[p + ".weight"], self.w[p + ".bias"], 1e-5)
    def _split(self, x): return x.reshape(x.shape[0], x.shape[1], 8, 128).transpose(0, 2, 1, 3)
    def _kv(self, x, p): return self._split(self._lin(x, p + ".key_net")), self._split(self._lin(x, p + ".value_net"))

    def _att(self, x, kv, p, causal=False):
        q = self._split(self._lin(x, p + ".query_net"))
        a = mx.fast.scaled_dot_product_attention(q, kv[0], kv[1], scale=128 ** -0.5, mask="causal" if causal else None)
        return self._lin(a.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], 1024), p + ".out_projection")

    def _step(self, ids, pos, cross, cache):
        x = self.w["embedding.token_embedding.weight"][mx.array([ids])] \
            + self.w["embedding.position_embedding.pos_enc"][mx.arange(pos, pos + len(ids))][None]
        x = self._norm(x, "embedding.layer_norm"); new = []
        for i in range(24):
            p = f"layers.{i}"; n = self._norm(x, p + ".layer_norm_1"); k, v = self._kv(n, p + ".first_sub_layer")
            if cache: k, v = mx.concatenate([cache[i][0], k], 2), mx.concatenate([cache[i][1], v], 2)
            new.append((k, v))
            x = x + self._att(n, (k, v), p + ".first_sub_layer", len(ids) > 1)
            x = x + self._att(self._norm(x, p + ".layer_norm_2"), cross[i], p + ".second_sub_layer")
            x = x + self._lin(mx.maximum(self._lin(self._norm(x, p + ".layer_norm_3"), p + ".third_sub_layer.dense_in"), 0),
                              p + ".third_sub_layer.dense_out")
        return self._lin(self._norm(x, "final_layer_norm")[:, -1:], "lm_head"), new

    def transcribe(self, audio, language="ml", mixed=False, max_tokens=160):
        """audio: 16 kHz mono float32, up to 15 s. mixed=True keeps English words in Latin letters."""
        audio = np.asarray(audio, np.float32)[:15 * 16000 - 160]
        mel = self.features(audio); n = mel.shape[1]
        x = np.zeros((1, 128, FRAMES), np.float32); x[0, :, :n] = mel
        mask = np.zeros((1, FRAMES), np.int32); mask[0, :n] = 1
        out = self.encoder.predict({"features": x, "mask": mask})
        enc = mx.array(out["encoder"][:, :int(np.ravel(out["lengths"])[0])]).astype(mx.float16)
        cross = [self._kv(enc, f"layers.{i}.second_sub_layer") for i in range(24)]
        ids = list(self.tok["mixed_prompts" if mixed else "prompts"][language]); pos, toks, cache = 0, [], None
        for _ in range(max_tokens):
            logits, cache = self._step(ids, pos, cross, cache)
            t = mx.argmax(logits[0, -1]).item(); pos += len(ids)
            if t == self.tok["eos_id"]: break
            toks.append(t); ids = [t]
        return "".join(self.tok["pieces"][t] for t in toks if t >= self.tok["special_count"]).replace("▁", " ").strip()
