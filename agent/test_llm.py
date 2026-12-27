"""Compare LLMs on the same Malayalam questions: test_llm.py [model folder]"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import talk
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
b = argparse.Namespace(); b.llm, b.tok = load(sys.argv[1] if len(sys.argv) > 1 else talk.LLM); b.gen, b.sampler = stream_generate, make_sampler(0.6, 0.9)
for turn in (["സുഖമാണോ"], ["ഇന്ന് ഉച്ചയ്ക്ക് എന്ത് കഴിക്കണം"], ["കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്", "അവിടെ കാണാൻ എന്തൊക്കെയുണ്ട്"], ["എനിക്ക് നല്ല തലവേദന ഉണ്ട് എന്ത് ചെയ്യണം"],
             ["നാളെ മീറ്റിംഗ് ഉണ്ട് പക്ഷേ എനിക്ക് പോകാൻ തോന്നുന്നില്ല"], ["ഒരു തമാശ പറയാമോ"], ["പന്ത്രണ്ടും ഏഴും കൂട്ടിയാൽ എത്രയാ"], ["എന്തൂട്ടാ ഗഡി വിശേഷം"], ["ഇഡ്ഡലി ഉണ്ടാക്കുന്നത് എങ്ങനെയാ"]):
    h = []
    for q in turn:
        h.append({"role": "user", "content": q}); t = time.time(); f = None; o = ""
        for x in talk.Brain.reply_tokens(b, h): f = f or time.time() - t; o += x
        h.append({"role": "assistant", "content": o}); print(f"{q}\n   -> {o.strip()}  [{f*1000:.0f} ms, {time.time()-t:.2f} s]")
