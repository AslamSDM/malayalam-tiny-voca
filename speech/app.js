// The first visit reloads once, before anything is loaded, so that sw.js can turn on several processor cores.
if (!crossOriginIsolated && 'serviceWorker' in navigator && isSecureContext && !sessionStorage.reloaded) {
  try { await navigator.serviceWorker.register('sw.js'); await Promise.race([navigator.serviceWorker.ready, new Promise((done) => setTimeout(done, 4000))]); sessionStorage.reloaded = 1; location.reload(); await new Promise(() => {}); } catch { /* one core works too */ }
}
const $ = (id) => document.getElementById(id), worker = new Worker('worker.js', { type: 'module' });
let id = 0, recorder, stream, timer;
const status = (text) => { $('status').textContent = text; };

async function hear(blob, said = '') {
  const mine = ++id; let sound;
  $('said').hidden = !said; $('said-text').textContent = said; $('text').value = ''; $('player').src && URL.revokeObjectURL($('player').src); $('player').src = URL.createObjectURL(blob); $('result').hidden = false;
  try { const context = new OfflineAudioContext(1, 1, 16000), audio = await context.decodeAudioData(await blob.arrayBuffer()); sound = audio.getChannelData(0).slice(); if (audio.numberOfChannels > 1) { const other = audio.getChannelData(1); sound = sound.map((v, i) => (v + other[i]) / 2); } }
  catch { return status('This file could not be opened as sound.'); }
  if (mine !== id) return;
  status('Listening…'); worker.postMessage({ id: mine, sound }, [sound.buffer]);
}

worker.onmessage = ({ data }) => {
  if (data.type === 'progress') { const part = Math.min(1, data.received / data.total); $('bar').hidden = part === 1; $('bar').value = part; if (!recorder) status(part < 1 ? `Loading the model… ${Math.round(part * 100)}%` : 'Starting the model…'); return; }
  if (data.type === 'ready') { if (!recorder && $('result').hidden) status('Ready.'); return; }
  if (data.id !== undefined && data.id !== id) return;
  if (data.type === 'text') $('text').value = data.text;
  if (data.type === 'done') { $('text').value = data.text; status(data.text ? `${data.seconds.toFixed(1)} s of sound read in ${data.time.toFixed(1)} s.` : 'No speech was found.'); document.body.dataset.done = data.id; }
  if (data.type === 'error') { $('bar').hidden = true; status(data.code === 'load' ? 'The model could not be loaded. Reload the page to try again.' : 'This sound could not be read.'); }
};
worker.onerror = () => status('This browser cannot run the model. Try a recent version of Chrome.');

$('record').onclick = async () => {
  if (recorder) { recorder.stop(); return; }
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: true, autoGainControl: true } }); }
  catch { return status('The microphone is blocked. Allow it in the browser, then try again.'); }
  worker.postMessage({ warm: true }); const chunks = [], start = Date.now(); recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => { clearInterval(timer); stream.getTracks().forEach((track) => track.stop()); const type = recorder.mimeType; recorder = undefined; $('record').textContent = 'Record'; $('record').classList.remove('on'); hear(new Blob(chunks, { type })); };
  recorder.start(); $('record').textContent = 'Stop'; $('record').classList.add('on'); const tick = () => status(`Recording… ${Math.round((Date.now() - start) / 1000)} s`); tick(); timer = setInterval(tick, 500);
};
$('file').onchange = () => { if ($('file').files[0]) hear($('file').files[0]); $('file').value = ''; };
$('copy').onclick = async () => { await navigator.clipboard.writeText($('text').value); $('copy').textContent = 'Copied'; setTimeout(() => { $('copy').textContent = 'Copy'; }, 1500); };
for (const { place, clips } of await (await fetch('examples/list.json')).json()) {
  const row = document.createElement('div'), name = document.createElement('h3'); row.className = 'place'; name.textContent = place; row.append(name);
  for (const clip of clips) {
    const button = document.createElement('button'); button.type = 'button'; button.textContent = clip.about; button.dataset.file = clip.file;
    button.onclick = async () => {
      if (recorder) return;
      const file = await fetch('examples/' + clip.file); if (!file.ok) return status('This clip could not be loaded.');
      hear(await file.blob(), clip.said); $('result').scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); $('player').play().catch(() => {});
    };
    row.append(button);
  }
  $('examples').append(row);
}
