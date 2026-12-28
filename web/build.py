"""Voice checkpoint and Manglish speller -> the files that the browser demo loads.

Weights are stored as 16-bit integers with one scale per tensor, and turned back into 32-bit floats when the page
loads the model. This halves the download. The calculation itself stays in 32 bits. (16-bit floats take the same
space but are coarser: with them the pitch drifts a little.)
"""
import gzip
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

from tiny_voca import manglish
from tiny_voca.export import export, metadata
from tiny_voca.infer import default_checkpoint, load_model


def pack_weights(model):
    graph, casts, kept = model.graph, [], []
    for tensor in graph.initializer:
        value = numpy_helper.to_array(tensor)
        if value.dtype == np.float32 and value.size >= 256 and np.abs(value).max() > 0:
            scale, name = np.float32(np.abs(value).max() / 32767), tensor.name
            kept += [numpy_helper.from_array(np.round(value / scale).astype(np.int16), name + "_int16"),
                     numpy_helper.from_array(scale, name + "_scale")]
            casts += [helper.make_node("Cast", [name + "_int16"], [name + "_float"], to=onnx.TensorProto.FLOAT),
                      helper.make_node("Mul", [name + "_float", name + "_scale"], [name])]
        else:
            kept.append(tensor)
    nodes = list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(kept)
    graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    return model


def build(checkpoint, external_noise=False, pack=pack_weights):
    voice = load_model(checkpoint)
    with tempfile.TemporaryDirectory() as folder:
        path = export(voice, Path(folder) / "voice.onnx", external_noise)
        return voice, pack(onnx.load(path)).SerializeToString()


def build_manglish():
    speller, letters, common, seen, hand = manglish.load()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "manglish.onnx"
        torch.onnx.export(speller, torch.ones(1, 7, dtype=torch.long), str(path), input_names=["letters"], output_names=["scores"],
                          dynamic_axes={"letters": {1: "length"}, "scores": {1: "steps"}}, opset_version=17, dynamo=False)
        model = pack_weights(onnx.load(path)).SerializeToString()
    return model, {"letters": letters, "common": common, "seen": seen, "hand": hand, "weights": {"common": manglish.COMMON, "seen": manglish.SEEN}}


if __name__ == "__main__":
    out, checkpoint = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else default_checkpoint()
    voice, data = build(checkpoint)
    (out / "voice.onnx.gz").write_bytes(gzip.compress(data, 9, mtime=0))
    model, words = build_manglish()
    (out / "manglish.onnx.gz").write_bytes(gzip.compress(model, 9, mtime=0))
    (out / "manglish.json.gz").write_bytes(gzip.compress(json.dumps(words, ensure_ascii=False, separators=(",", ":")).encode(), 9, mtime=0))
    (out / "voice.json").write_text(json.dumps(metadata(voice, checkpoint), ensure_ascii=False), encoding="utf-8")
