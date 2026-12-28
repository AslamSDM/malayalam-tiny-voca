// Manglish (Malayalam in English letters) -> Malayalam script. A port of src/tiny_voca/manglish.py: keep them alike.
// web/test.mjs compares the two.
const LATIN = /[A-Za-z]+(?:['’][A-Za-z]+)*/g;
const BEAM = 10, LETTERS = 6, PRUNE = Math.log(0.001);

const add = (a, b) => a === -Infinity ? b : b === -Infinity ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
const order = (a, b) => { for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] - b[i]; return a.length - b.length; };

// CTC prefix beam search over [steps, classes] log probabilities -> [[letter ids, log probability]].
function beam(scores, classes) {
  let kept = [{ ids: [], blank: 0, letter: -Infinity }];
  for (let at = 0; at < scores.length; at += classes) {
    const step = scores.subarray(at, at + classes);
    const tried = Array.from(step.keys()).slice(1).sort((a, b) => step[b] - step[a] || a - b).slice(0, LETTERS).filter((i) => step[i] > PRUNE);
    const fresh = new Map();
    const entry = (ids) => { const key = ids.join(); if (!fresh.has(key)) fresh.set(key, { ids, blank: -Infinity, letter: -Infinity }); return fresh.get(key); };
    for (const { ids, blank, letter } of kept) {
      const total = add(blank, letter), last = ids.at(-1), same = entry(ids);
      if (ids.length) same.letter = add(same.letter, letter + step[last]);
      same.blank = add(same.blank, total + step[0]);
      for (const i of tried) { const longer = entry([...ids, i]); longer.letter = add(longer.letter, (last === i ? blank : total) + step[i]); }
    }
    kept = [...fresh.values()].sort((a, b) => add(b.blank, b.letter) - add(a.blank, a.letter) || order(a.ids, b.ids)).slice(0, BEAM);
  }
  return kept.map(({ ids, blank, letter }) => [ids, add(blank, letter)]);
}

// score: BigInt64Array of letters (a = 1) -> Promise of a Float32Array of log probabilities
export function makeManglish(data, score) {
  const cache = new Map(Object.entries(data.hand)), common = new Map(Object.entries(data.common)), seen = new Map(Object.entries(data.seen));
  async function word(roman) {
    const key = roman.toLowerCase().replace(/[^a-z]/g, '');
    if (!cache.has(key)) {
      const known = seen.get(key) ?? [];
      const ranked = beam(await score(BigInt64Array.from(key, (c) => BigInt(c.charCodeAt(0) - 96))), data.letters.length + 1).filter(([ids]) => ids.length)
        .map(([ids, value]) => { const native = ids.map((i) => data.letters[i - 1]).join('');
          return [native, value + data.weights.common * (common.get(native) ?? 0) + data.weights.seen * known.includes(native)]; })
        .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
      cache.set(key, ranked[0]?.[0] ?? roman);
    }
    return cache.get(key);
  }
  return async (text) => {
    const found = [...new Set(text.match(LATIN) ?? [])], made = new Map();
    for (const roman of found) made.set(roman, await word(roman));
    return text.replace(LATIN, (roman) => made.get(roman));
  };
}
