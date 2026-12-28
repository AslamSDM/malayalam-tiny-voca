// Loads the voice and makes the audio, away from the page.
// In: {type: 'load'}, {type: 'speak', id, text, voice, speed, pitch}, {type: 'stop'}
// Out: progress, ready, reading (the text in Malayalam script, when Manglish was typed), sentence (audio, as soon as it is made), done, error (code: 'unknown' | 'empty' | 'load' | 'other')
import * as ort from './assets/ort.wasm.min.mjs';
import createEspeak from './assets/espeak-ng.js';
import { makeManglish } from './manglish.js';
import { finished, makeFrontend, sentences, shorter } from './frontend.js';

let voice, session, frontend, convert, current = 0, loading;

const FILES = ['voice.onnx.gz', 'espeak.wasm.gz', 'ort.wasm.gz', 'manglish.onnx.gz', 'manglish.json.gz'];

async function download() {
  const responses = await Promise.all(FILES.map((name) => fetch('assets/' + name)));
  const bad = responses.find((response) => !response.ok);
  if (bad) throw new Error(`${bad.url}: ${bad.status}`);
  const total = responses.reduce((sum, response) => sum + Number(response.headers.get('content-length')), 0);
  let received = 0;
  return Promise.all(responses.map(async (response) => {
    const chunks = [];
    for (const reader = response.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); received += value.length;
      postMessage({ type: 'progress', received, total });
    }
    const blob = new Blob(chunks);
    // A server that sends .gz files with "Content-Encoding: gzip" has already unpacked them.
    const [a, b] = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
    const body = a === 0x1f && b === 0x8b ? new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))) : new Response(blob);
    return body.arrayBuffer();
  }));
}

async function load() {
  const [[model, espeak, runtime, speller, words], info] = await Promise.all([download(), fetch('assets/voice.json').then((response) => response.json())]);
  voice = info;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('assets/', import.meta.url).href;
  ort.env.wasm.wasmBinary = runtime;
  const [made, compiled] = await Promise.all([
    ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ['wasm'] }), WebAssembly.compile(espeak)]);
  session = made; ort.env.wasm.wasmBinary = undefined;  // running now; the download is no longer needed
  const letters = await ort.InferenceSession.create(new Uint8Array(speller), { executionProviders: ['wasm'] });
  convert = makeManglish(JSON.parse(new TextDecoder().decode(words)), async (ids) =>
    (await letters.run({ letters: new ort.Tensor('int64', ids, [1, ids.length]) })).scores.data);
  frontend = makeFrontend(createEspeak, compiled, voice.symbols);
  await render(await frontend.phonemize('ശരി.'), voice.voices[0], 1, 0);  // the first run is slow; do it before anyone waits for it
}

async function render(phones, who, speed, pitch) {
  const row = (values) => new ort.Tensor('int64', BigInt64Array.from(values, BigInt), [1, values.length]);
  const one = (value) => new ort.Tensor('float32', Float32Array.of(value), [1]);
  const { audio, durations } = await session.run({ tokens: row(phones.ids), stress: row(phones.stress),
    voice: new ort.Tensor('int64', BigInt64Array.of(BigInt(who.index ?? 0)), [1]), speed: one(speed),
    pitch_shift: one(pitch + (who.pitch_shift ?? 0)), pitch_range: one(who.pitch_range ?? 1), formant: one(who.formant ?? 1) });
  const frames = durations.data.reduce((sum, value) => sum + Number(value), 0);
  return frames > voice.max_frames ? null : audio.data;  // null: too long for one call
}

async function speak({ id, text: typed, voice: name, speed, pitch }) {
  const text = await convert(typed);
  if (id !== current) return;
  if (text !== typed) postMessage({ type: 'reading', id, text });
  const who = voice.voices.find((item) => item.name === name) ?? voice.voices[0];
  const parts = sentences(finished(text));
  const fail = (code, words) => postMessage({ type: 'error', id, code, words });
  // Read every sentence first, so a word the voice cannot say is reported before any sound.
  await frontend.phonemize(text);  // one eSpeak call for all the words; the sentences below find them in the cache
  const read = await Promise.all(parts.map((part) => frontend.phonemize(part)));
  const unknown = [...new Set(read.flatMap((phones) => phones?.unknown ?? []))];
  if (unknown.length) return fail('unknown', unknown);
  if (!read.some(Boolean)) return fail('empty');
  let modelTime = 0;
  const say = async (part, phones) => {
    if (!phones || id !== current) return;
    if (phones.ids.length <= voice.max_tokens - 12) {
      const start = performance.now();
      const audio = await render(phones, who, speed, pitch);
      modelTime += performance.now() - start;
      if (audio) {
        const loudest = audio.reduce((most, value) => Math.max(most, Math.abs(value)), 0);
        // The voice peaks near 0.3, which is faint on a phone. The gain is the same for every sentence unless one would clip.
        const gain = Math.min(2.5, 0.99 / loudest), wave = audio.map((value) => value * gain);
        // Lets a "stop" that arrived meanwhile through before the next sentence.
        await new Promise((resolve) => setTimeout(resolve));
        if (id === current) postMessage({ type: 'sentence', id, audio: wave, sampleRate: voice.sample_rate }, [wave.buffer]);
        return;
      }
    }
    const pieces = shorter(part);
    if (!pieces.length) throw new Error('word too long');
    for (const piece of pieces) await say(piece, await frontend.phonemize(piece));
  };
  for (const [index, part] of parts.entries()) await say(part, read[index]);
  if (id === current) postMessage({ type: 'done', id, modelTime });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'stop') { current = 0; return; }
    if (data.type === 'speak') current = data.id;
    try { await (loading ??= load()); } catch (error) { loading = undefined; console.error(error); postMessage({ type: 'error', id: data.id, code: 'load' }); return; }
    if (data.type === 'load') postMessage({ type: 'ready' });
    else if (data.id === current) await speak(data);
  } catch (error) {
    console.error(error);
    postMessage({ type: 'error', id: data.id, code: 'other' });
  }
};
