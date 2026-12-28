// Compares the browser code with the Python code: node web/test.mjs [all]
//   words and texts -> the same phoneme ids; "all" checks the whole lexicon instead of 3,000 words
//   the voice in WebAssembly -> the same waveform as PyTorch
//   the packed 16-bit voice -> nearly the same spectrum. Its waves drift by a fraction of a cycle, so samples cannot be
//   compared. The yardstick is how much two runs of the voice differ when only the random noise changes.
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { gunzipSync } from 'node:zlib';
import * as ort from 'onnxruntime-web/wasm';
import createEspeak from './public/assets/espeak-ng.js';
import { makeManglish } from './public/manglish.js';
import { finished, makeFrontend, sentences, shorter } from './public/frontend.js';

const here = import.meta.dirname, assets = path.join(here, 'public/assets');
const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'ml-web-'));
const TEXTS = [
  'നമസ്കാരം, സുഖമാണോ?', 'വില 250 രൂപ', '“ശരി” - അവൻ പറഞ്ഞു... പോകാം!', 'അവൾ‍ വന്നു; (നാളെ) പോകും: 3.5 കിലോ', 'നാളെ meeting ഉണ്ട്',
  '...', '😀 ശരി 😀', 'സന്ധി-സമാസം -- രണ്ടും', "‘അതെ’ [ശരി] {വേണ്ട}", 'ഒന്ന്\nരണ്ട്\t മൂന്ന് ', '൧൨൩ രൂപ', 'രാമൻ്റെ വീട്', 'അവന്‍ പാല്‍ കുടിച്ചു।  ശരി', 'ഹലോ :)', 'രാവിലെ 10:30-ന് വരാം', 'മഴ,', 'a_b മഴ_വെയിൽ',
  fs.readFileSync(path.join(here, '../samples/long_paragraph.txt'), 'utf8'),
];
const MANGLISH = ['Eda, sughamano? Njan nale varam.', 'office il meeting undo', "vishakkunnu vaikunneram thrissur", 'ഞാൻ ready aanu, 5 maniku', 'zzz q pfft', "amma'yude kaapi",
  'kadappurathu puthiya pachakkari ninnu thalavedana kalyanathinu ellarum urakkam bhakshanam pusthakam sundaram koduthu thirichu'];
fs.writeFileSync(path.join(temp, 'manglish.json'), JSON.stringify(MANGLISH));
fs.writeFileSync(path.join(temp, 'texts.json'), JSON.stringify(TEXTS));
const python = (code) => { if (spawnSync(path.join(here, '../.venv/bin/python'), ['-W', 'ignore', '-c', code, temp], { stdio: 'inherit' }).status) process.exit(1); };
python(`
import json, sys, torch
sys.path.insert(0, ${JSON.stringify(here)})
from tiny_voca import malayalam as ml, manglish
from tiny_voca.export import Exportable
from tiny_voca.infer import default_checkpoint, finished, shorter
from tiny_voca.text import NothingToPronounce
from tiny_voca.voices import VOICES
from build import build
folder, texts = sys.argv[1], json.load(open(sys.argv[1] + "/texts.json"))
def phones(text):
    try: p = ml.phonemize(text)
    except NothingToPronounce: return None
    return {"ids": p.ids, "stress": p.stress, "unknown": p.unknown}
made = list(VOICES.values())   # each sentence takes the next voice
result = [{"phones": phones(t), "finished": finished(t), "sentences": ml.sentences(finished(t)), "shorter": shorter(t.strip())} for t in texts]
voice, packed = build(default_checkpoint(), external_noise=True)
open(folder + "/packed.onnx", "wb").write(packed)
open(folder + "/plain.onnx", "wb").write(build(default_checkpoint(), external_noise=True, pack=lambda model: model)[1])
model, one, spoken = Exportable(voice, True).eval(), lambda v: torch.tensor([v]), [ml.phonemize(s) for s in ml.sentences(texts[-1])]
for seed, name in enumerate(("torch", "other")):
    noise = torch.randn(1, voice.config.hop * voice.config.max_frames, generator=torch.Generator().manual_seed(seed))
    if not seed: noise.numpy().tofile(folder + "/noise")
    with torch.no_grad():
        for i, p in enumerate(spoken):
            v = made[i % len(made)]
            model(torch.tensor([p.ids]), torch.tensor([p.stress]), one(0), one(1.), one(v.pitch_shift), one(v.pitch_range), one(v.formant), noise)[0].numpy().tofile(f"{folder}/{name}{i}")
json.dump({"manglish": [manglish.convert(t) for t in json.load(open(folder + "/manglish.json"))], "texts": result, "spoken": len(spoken)}, open(folder + "/expected.json", "w"))
`);

let failed = 0;
const check = (name, good, detail = '') => { console.log(good ? 'ok  ' : 'FAIL', name, detail); failed += !good; };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const floats = (name) => { const b = fs.readFileSync(path.join(temp, name)); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const expected = JSON.parse(fs.readFileSync(path.join(temp, 'expected.json')));
const { symbols, voices } = JSON.parse(fs.readFileSync(path.join(assets, 'voice.json')));
const espeak = await WebAssembly.compile(gunzipSync(fs.readFileSync(path.join(assets, 'espeak.wasm.gz'))));
let copies = 0;
const { phonemize } = makeFrontend((options) => { copies++; return createEspeak(options); }, espeak, symbols);

for (const [i, text] of TEXTS.entries()) {
  const want = expected.texts[i], name = JSON.stringify(text.slice(0, 30));
  const got = { phones: await phonemize(text), finished: finished(text), sentences: sentences(finished(text)), shorter: shorter(text.trim()) };
  for (const key of Object.keys(got)) if (!same(got[key], want[key])) check(`${name} ${key}`, false, JSON.stringify([got[key], want[key]]));
}
check(`${TEXTS.length} texts match Python`, !failed);

// The lexicon holds what the model was trained on. Words outside the symbol list become <unk> on both sides.
const lexicon = Object.entries(JSON.parse(fs.readFileSync(path.join(here, '../src/tiny_voca/assets_ml/lexicon.json'))));
const step = process.argv[2] === 'all' ? 1 : Math.floor(lexicon.length / 3000), words = lexicon.filter((_, i) => i % step === 0);
const id = new Map(symbols.map((s, i) => [s, i]));
let wrong = [];
for (let i = 0; i < words.length; i += 500) {
  const batch = words.slice(i, i + 500); await phonemize(batch.map(([w]) => w).join(' '));
  for (const [word, units] of batch) {
    const got = await phonemize(word), known = units.length && units.every(([p]) => id.has(p));
    if (!same(got.ids.slice(1, -1), known ? units.map(([p]) => id.get(p)) : [id.get('<unk>')]) || (known && !same(got.stress.slice(1, -1), units.map(([, s]) => s)))) wrong.push(word);
  }
}
check(`${words.length} lexicon words match`, !wrong.length, wrong.slice(0, 5).join(' '));
check('eSpeak is loaded once', copies === 1, `${copies} copies; each one takes 32 MB`);

ort.env.wasm.numThreads = 1;
const speller = await ort.InferenceSession.create(new Uint8Array(gunzipSync(fs.readFileSync(path.join(assets, 'manglish.onnx.gz')))), { executionProviders: ['wasm'] });
const convert = makeManglish(JSON.parse(gunzipSync(fs.readFileSync(path.join(assets, 'manglish.json.gz')))), async (ids) => (await speller.run({ letters: new ort.Tensor('int64', ids, [1, ids.length]) })).scores.data);
const typing = performance.now(), converted = []; for (const text of MANGLISH) converted.push(await convert(text));
check('Manglish matches Python', same(converted, expected.manglish), `${(performance.now() - typing).toFixed(0)} ms; ${converted[0]}`);
if (!same(converted, expected.manglish)) console.log(converted, expected.manglish);
const noise = floats('noise'), one = (v) => new ort.Tensor('float32', Float32Array.of(v), [1]), row = (v) => new ort.Tensor('int64', BigInt64Array.from(v, BigInt), [1, v.length]);
const spoken = sentences(TEXTS.at(-1)); let worst = Infinity, seconds = 0, time = 0, lengths = true;
check('sentence count', spoken.length === expected.spoken);
for (const name of ['plain', 'packed']) {
  const session = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync(path.join(temp, name + '.onnx'))), { executionProviders: ['wasm'] });
  for (const [i, sentence] of spoken.entries()) {
    const who = voices[i % voices.length], p = await phonemize(sentence), start = performance.now();
    const { audio } = await session.run({ tokens: row(p.ids), stress: row(p.stress), voice: new ort.Tensor('int64', BigInt64Array.of(0n), [1]),
      speed: one(1), pitch_shift: one(who.pitch_shift), pitch_range: one(who.pitch_range), formant: one(who.formant), noise: new ort.Tensor('float32', noise, [1, noise.length]) });
    const want = floats('torch' + i); lengths &&= want.length === audio.data.length;
    fs.writeFileSync(path.join(temp, name + i), audio.data);
    if (name === 'packed') { time += performance.now() - start; seconds += audio.data.length / 24000; continue; }
    let error = 0, power = 0;
    want.forEach((v, k) => { error += (v - audio.data[k]) ** 2; power += v * v; });
    worst = Math.min(worst, 10 * Math.log10(power / error));
  }
}
check('same length as PyTorch', lengths, `${seconds.toFixed(1)} s of speech in ${time.toFixed(0)} ms`);
check('waveform matches PyTorch', worst > 30, `lowest signal-to-error ${worst.toFixed(1)} dB`);
python(`
import json, sys, numpy as np, torch
folder, count = sys.argv[1], ${spoken.length}
def spectrum(name): return torch.log(torch.stft(torch.from_numpy(np.fromfile(folder + "/" + name, np.float32)), 1024, 256, window=torch.hann_window(1024), return_complex=True).abs() + 1e-3)
def apart(name): return [float((spectrum(f"torch{i}") - spectrum(f"{name}{i}")).abs().mean()) for i in range(count)]
json.dump([a / b for a, b in zip(apart("packed"), apart("other"))], open(folder + "/ratios.json", "w"))
`);
const ratio = Math.max(...JSON.parse(fs.readFileSync(path.join(temp, 'ratios.json'))));
check('packed voice sounds the same', ratio < 0.5, `spectrum change is at most ${ratio.toFixed(2)} of the normal run-to-run change`);
fs.rmSync(temp, { recursive: true });
process.exit(failed ? 1 : 0);
