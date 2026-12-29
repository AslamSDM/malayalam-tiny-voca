#!/bin/bash
# web/build.sh          build the browser demo into web/public/assets (run ./setup.sh first; needs Node.js)
# web/build.sh serve    the same, then open it at http://localhost:8017
# CHECKPOINT=file.pt web/build.sh    use another voice file
set -e; cd "$(dirname "$0")"; PY=../.venv/bin/python; A=public/assets
[ -x "$PY" ] || { echo "Run ./setup.sh first."; exit 1; }
command -v npm >/dev/null || { echo "Install Node.js first: https://nodejs.org"; exit 1; }
npm ci --silent --no-audit --no-fund
$PY -c "import onnx" 2>/dev/null || if command -v uv >/dev/null; then uv pip install -q --python $PY -e "..[web]"; else $PY -m pip install -q -e "..[web]"; fi
mkdir -p $A
$PY -W ignore build.py $A ${CHECKPOINT:+"$CHECKPOINT"}
ORT=node_modules/onnxruntime-web/dist; ES=node_modules/espeak-ng/dist
cp $ORT/ort.wasm.min.mjs $ORT/ort-wasm-simd-threaded.mjs $ES/espeak-ng.js $A/
cp $ES/../LICENSE $A/ESPEAK-LICENSE.txt
gzip -9nc $ORT/ort-wasm-simd-threaded.wasm > $A/ort.wasm.gz &
gzip -9nc $ES/espeak-ng.wasm > $A/espeak.wasm.gz & wait
# The speech-to-text model was trained outside this repo: take the published copy when it is missing.
B=public/speech/assets; mkdir -p $B
cp $ORT/ort.wasm.min.mjs $ORT/ort-wasm-simd-threaded.mjs $B/    # copies: sw.js only covers the speech folder
for f in pieces.json asr.onnx.gz; do [ -f $B/$f ] || { curl -fL --retry 3 -o $B/$f.part https://aslamsdm.github.io/malayalam-tiny-voca/speech/assets/$f && mv $B/$f.part $B/$f; }; done
du -ch $A/*.gz | tail -1
if [ "$1" = serve ]; then echo "Open http://localhost:8017 (Ctrl+C stops it)"; exec $PY -m http.server 8017 --bind 127.0.0.1 --directory public; fi
