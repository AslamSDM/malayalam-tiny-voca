const $ = (id) => document.getElementById(id);
const EXAMPLES = {
  'വിശേഷം': 'നമസ്കാരം, സുഖമാണോ? ഇന്ന് നല്ല മഴയാണ്.',
  'ചായ': 'അമ്മേ, ഒരു ചായ കൂടി തരുമോ? പഴംപൊരിയും വേണം!',
  'അക്കങ്ങൾ': 'ടിക്കറ്റിന് 250 രൂപയാണ്. 12 പേർ വരും.',
  'Manglish': 'Eda, sughamano? Njan nale varam. Mazha undo avide?',
  'കഥ': 'കേരളത്തിലെ മഴക്കാലം ഒരു പ്രത്യേക അനുഭവമാണ്. പുഴകളും തോടുകളും നിറഞ്ഞൊഴുകും, പാടങ്ങൾ പച്ചപ്പണിയും. നിങ്ങൾക്കും അങ്ങനെ ഒരു ഓർമ്മ ഉണ്ടോ?',
};
const MESSAGES = {
  unknown: (words) => `The voice cannot read these words. Write them in Malayalam script or in plain English letters without accents: ${words.join(', ')}`,
  empty: () => 'Type some Malayalam text first.',
  load: () => 'The download stopped. Check your connection, then press Speak again.',
  other: () => 'The voice could not read this text. Try a shorter or simpler text.',
};
// The same names as src/tiny_voca/voices.py, shown before the voice is downloaded.
const VOICES = { Jahnavi: 'Jahnavi', deep: 'Woman, deep', young: 'Woman, young', bright: 'Woman, bright', man: 'Man', 'older-man': 'Man, older' };
const SEMITONE = Math.log(2) / 12;

const worker = new Worker('worker.js', { type: 'module' });
let context, id = 0, busy = false, ready = false, chunks = [], sources = new Set(), next = 0, started = 0, first = 0;

const status = (text) => { $('status').textContent = text; };
const button = () => { $('speak').textContent = busy || sources.size ? 'Stop' : 'Speak'; };

function stop() {
  id += 1; busy = false;
  worker.postMessage({ type: 'stop' });
  for (const source of sources) { source.onended = null; source.stop(); source.disconnect(); }
  sources.clear(); $('bar').hidden = true; button();
}

function play(samples, rate) {
  const buffer = context.createBuffer(1, samples.length, rate), source = context.createBufferSource();
  buffer.copyToChannel(samples, 0);
  source.buffer = buffer; source.connect(context.destination);
  source.onended = () => { source.disconnect(); sources.delete(source); button(); };
  next = Math.max(next, context.currentTime + 0.05);  // each sentence starts where the one before it ends
  source.start(next); next += samples.length / rate; sources.add(source);
}

function wav(parts, rate) {
  const length = parts.reduce((sum, part) => sum + part.length, 0), view = new DataView(new ArrayBuffer(44 + length * 2));
  const word = (at, text) => [...text].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  word(0, 'RIFF'); view.setUint32(4, 36 + length * 2, true); word(8, 'WAVEfmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true); word(36, 'data'); view.setUint32(40, length * 2, true);
  let at = 44;
  for (const part of parts) for (const value of part) { view.setInt16(at, value * 32767, true); at += 2; }
  return new Blob([view], { type: 'audio/wav' });
}

function speak() {
  stop();
  $('audio').pause();
  context ??= new AudioContext();
  context.resume();  // browsers allow sound only after a press
  busy = true; chunks = []; next = 0; first = 0; started = performance.now();
  $('result').hidden = $('reading').hidden = true; button();
  status(ready ? 'Making the audio…' : 'Loading the voice…');
  worker.postMessage({ type: 'speak', id, text: $('text').value, voice: $('form').elements.voice.value, speed: +$('speed').value, pitch: $('pitch').value * SEMITONE });
}

worker.onmessage = ({ data }) => {
  if (data.type === 'progress') {
    if (!busy) return;
    const part = Math.min(1, data.received / (data.total || Infinity));
    $('bar').hidden = part === 1; $('bar').value = part;
    status(part < 1 ? `Loading the voice… ${Math.round(part * 100)}%` : 'Starting the voice…');
    return;
  }
  if (data.id !== id) return;  // an older request
  if (data.type === 'reading') {
    $('reading-text').textContent = data.text; $('reading').hidden = false;
  } else if (data.type === 'sentence') {
    first ||= performance.now() - started;
    chunks.push(data.audio); play(data.audio, data.sampleRate); chunks.rate = data.sampleRate;
  } else if (data.type === 'done') {
    const seconds = chunks.reduce((sum, chunk) => sum + chunk.length, 0) / chunks.rate;
    busy = false; button();
    status(`${seconds.toFixed(1)} seconds of speech, made in ${(data.modelTime / 1000).toFixed(2)} seconds.`);
    URL.revokeObjectURL($('audio').src);
    $('audio').src = $('save').href = URL.createObjectURL(wav(chunks, chunks.rate));
    $('result').hidden = false; ready = true; chunks = [];
    document.body.dataset.firstSound = Math.round(first);
  } else if (data.type === 'error') {
    stop(); status(MESSAGES[data.code](data.words));
  }
};
worker.onerror = () => { stop(); status('This browser cannot run the voice. Try a current version of Chrome on a computer.'); };

$('form').addEventListener('submit', (event) => { event.preventDefault(); if (busy || sources.size) { stop(); status(''); } else speak(); });
$('edit').onclick = () => { $('text').value = $('reading-text').textContent; $('reading').hidden = true; $('text').focus(); };
$('text').addEventListener('keydown', (event) => { if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) { event.preventDefault(); speak(); } });
$('speed').addEventListener('input', () => { $('speed-value').textContent = `${(+$('speed').value).toFixed(2)}×`; });
$('pitch').addEventListener('input', () => { const v = +$('pitch').value; $('pitch-value').textContent = v > 0 ? `+${v}` : `${v}`; });
for (const [name, label] of Object.entries(VOICES)) {
  const choice = document.createElement('label'), input = document.createElement('input');
  Object.assign(input, { type: 'radio', name: 'voice', value: name, checked: name === 'Jahnavi' });
  input.onchange = () => { if (ready) speak(); };  // hear the new voice at once
  choice.append(input, label); $('voices').append(choice);
}
for (const [name, text] of Object.entries(EXAMPLES)) {
  const example = document.createElement('button');
  example.type = 'button'; example.textContent = name;
  example.onclick = () => { $('text').value = text; speak(); };
  $('examples').append(example);
}
