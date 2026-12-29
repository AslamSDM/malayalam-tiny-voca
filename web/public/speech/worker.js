// In: {id, sound: 16 kHz Float32Array} or {warm: true}. Out: progress, ready, text (after each part), done, error
import * as ort from './assets/ort.wasm.min.mjs';
const RATE = 16000, BLANK = 256;
let loading, session, pieces;
const unpack = async (blob) => { const [a, b] = new Uint8Array(await blob.slice(0, 2).arrayBuffer()); return (a === 0x1f && b === 0x8b ? new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))) : blob).arrayBuffer(); };

async function load() {
  const files = await Promise.all(['assets/asr.onnx.gz', '../assets/ort.wasm.gz'].map((name) => fetch(name)));
  if (files.some((file) => !file.ok)) throw new Error('download');
  const total = files.reduce((sum, file) => sum + Number(file.headers.get('content-length')), 0); let received = 0;
  const [model, runtime] = await Promise.all(files.map(async (file) => {
    const chunks = [];
    for (const reader = file.body.getReader(); ;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); received += value.length; postMessage({ type: 'progress', received, total }); }
    return unpack(new Blob(chunks));
  }));
  pieces = await (await fetch('assets/pieces.json')).json();
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.wasm.wasmPaths = new URL('assets/', import.meta.url).href; ort.env.wasm.wasmBinary = runtime;
  session = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ['wasm'] }); ort.env.wasm.wasmBinary = undefined;
  await read(new Float32Array(RATE));
  postMessage({ type: 'ready', threads: ort.env.wasm.numThreads });
}

async function read(sound) {
  const { scores } = await session.run({ sound: new ort.Tensor('float32', sound, [1, sound.length]) });
  const [, steps, classes] = scores.dims; let text = '', last = -1;
  for (let i = 0; i < steps; i++) {      // the best piece at each step; repeats and blanks are dropped
    let best = 0; for (let j = 1; j < classes; j++) if (scores.data[i * classes + j] > scores.data[i * classes + best]) best = j;
    if (best !== last && best !== BLANK && best) text += pieces[best];
    last = best;
  }
  scores.dispose(); return text.replaceAll('▁', ' ').trim();
}

// The model learned from clips of up to 15 s: cut longer sound at its quietest point between 8 and 14 s.
function* parts(sound) {
  while (sound.length > 14.5 * RATE) {
    let cut = 0, least = Infinity;
    for (let at = 8 * RATE; at < 14 * RATE; at += 800) { let e = 0; for (let i = at; i < at + 1600; i++) e += sound[i] ** 2; if (e < least) { least = e; cut = at + 800; } }
    yield sound.slice(0, cut); sound = sound.subarray(cut);
  }
  if (sound.length > 0.2 * RATE) yield sound.slice();
}

// Given silence, the model makes up a word. Real speech has at least some 50 ms blocks above this level, even when quiet.
function silent(sound) {
  let loud = 0;
  for (let at = 0; at + 800 <= sound.length; at += 800) { let e = 0; for (let i = at; i < at + 800; i++) e += sound[i] ** 2; loud += e / 800 > 0.003 ** 2; }
  return loud < 3;
}

let queue = Promise.resolve();
onmessage = ({ data }) => { queue = queue.then(async () => {
  try {
    await (loading ??= load()); if (data.warm) return;
    const start = performance.now(), found = [];
    for (const part of parts(data.sound)) { const text = silent(part) ? '' : await read(part); if (text) found.push(text); postMessage({ type: 'text', id: data.id, text: found.join(' ') }); }
    postMessage({ type: 'done', id: data.id, text: found.join(' '), seconds: data.sound.length / RATE, time: (performance.now() - start) / 1000 });
  } catch (error) { console.error(error); if (!session) loading = undefined; postMessage({ type: 'error', id: data.id, code: session ? 'read' : 'load' }); }
}); };
