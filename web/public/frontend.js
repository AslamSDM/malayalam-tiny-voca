// Text -> phoneme ids. A port of src/tiny_voca/malayalam.py and of finished() and shorter() in infer.py:
// keep them alike. web/test.mjs compares the two.
const PUNCTUATION = new Set([',', '.', '?', '!', ';', ':', '"', "'", '(', ')', '—', '…']);
const QUOTES = { '‘': "'", '’': "'", '‚': "'", '‛': "'", '`': "'", '´': "'", '“': '"', '”': '"', '„': '"', '‟': '"', '«': '"', '»': '"',
  '–': '—', '―': '—', '[': '(', '{': '(', ']': ')', '}': ')' };
const LATIN = /[A-Za-z]/;

const normalize = (text) => text.normalize('NFC').normalize('NFKC').replace(/./gsu, (c) => QUOTES[c] ?? c)
  .replace(/\.{3,}/g, '…').replace(/-{2,}|\s-\s/g, '—').replace(/\s+/g, ' ').trim().replaceAll('-', ' ');

export const sentences = (text) => text.trim().split(/(?<=[.!?…।])\s+/).filter((part) => /[\p{L}\p{N}]/u.test(part));

export function finished(text) {
  const body = text.trimEnd();
  if (!body) return text;
  const last = body.split(/\s+/).pop();
  const marked = /[\p{L}\p{N}]/u.test(last) ? /[.!?…,;:]["'”’)\]»]*$/.test(last) : /[.!?…]/.test(last) || /^[,;:]$/.test(last);
  return marked ? text : body + '.';
}

// A sentence in smaller pieces: after commas if it has any, else in two between words. [] for one word.
export function shorter(text) {
  const pieces = text.split(/(?<=[,;:—])\s+/);
  if (pieces.length > 1) return pieces;
  const words = text.split(' ');
  const half = Math.ceil(words.length / 2);
  return words.length < 2 ? [] : [words.slice(0, half).join(' '), words.slice(half).join(' ')];
}

function segments(text) {
  const out = [];
  let word = '';
  const flush = () => { if (word) out.push({ word }); word = ''; };
  for (const char of normalize(text)) {
    if (/[\p{L}\p{N}\p{M}_\u200c\u200d]/u.test(char)) { word += char; continue; }
    flush();
    if (PUNCTUATION.has(char)) out.push({ mark: char });
  }
  flush();
  return out;
}

const parse = (line) => line.split(/[_\s]+/).map((unit) => [
  unit.replace(/[ˈˌ]/g, '').replace(/\p{Cf}/gu, ''), unit.includes('ˈ') ? 1 : unit.includes('ˌ') ? 2 : 0]).filter(([phone]) => phone);

// create: the default export of espeak-ng.js. wasm: a compiled WebAssembly.Module, so each call starts fast.
export function makeFrontend(create, wasm, symbols) {
  const ids = new Map(symbols.map((symbol, index) => [symbol, index]));
  const cache = new Map();

  async function espeak(words) {
    const instance = await create({
      arguments: ['-q', '--ipa', '--sep=_', '-v', 'ml', '--phonout', 'out.txt', '-f', 'in.txt'],
      preRun: [(module) => module.FS.writeFile('in.txt', words.join('.\n') + '.\n')],
      instantiateWasm(imports, done) { WebAssembly.instantiate(wasm, imports).then((made) => done(made, wasm)); return {}; },
      print() {}, printErr() {},
    });
    const lines = instance.FS.readFile('out.txt', { encoding: 'utf8' }).split('\n').filter((line) => line.trim());
    if (lines.length === words.length) return lines.map(parse);
    if (words.length === 1) return [parse(lines.join(' '))];
    const half = words.length >> 1;
    return [...await espeak(words.slice(0, half)), ...await espeak(words.slice(half))];
  }

  async function load(words) {
    const fresh = [...new Set(words)].filter((word) => !cache.has(word));
    if (!fresh.length) return;
    const units = await espeak(fresh);
    fresh.forEach((word, index) => cache.set(word, units[index]));
  }

  // null when there is no word to say. unknown: words this voice cannot read.
  async function phonemize(text) {
    const pieces = segments(text);
    if (!pieces.some((piece) => piece.word)) return null;
    await load(pieces.filter((piece) => piece.word && !LATIN.test(piece.word)).map((piece) => piece.word));
    const labels = ['<bos>'], stress = [0], unknown = [];
    const add = (label, level = 0) => { labels.push(label); stress.push(level); };
    for (const { mark, word } of pieces) {
      if (mark) { add(mark); continue; }
      if (labels.length > 1 && !PUNCTUATION.has(labels.at(-1))) add('<sp>');
      const units = LATIN.test(word) ? [] : cache.get(word);
      if (!units.length || units.some(([phone]) => !ids.has(phone))) { unknown.push(word); add('<unk>'); } else units.forEach((unit) => add(...unit));
    }
    add('<eos>');
    return { ids: labels.map((label) => ids.get(label)), stress, unknown };
  }

  return { phonemize, load };
}
