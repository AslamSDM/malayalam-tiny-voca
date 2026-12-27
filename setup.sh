#!/bin/bash
# ./setup.sh         the voice only
# ./setup.sh --talk  the voice and the voice agent (Apple Silicon Mac, macOS 15 or later; downloads about 6.5 GB more)
set -e; cd "$(dirname "$0")"; EXTRA=
if [ "$1" = "--talk" ]; then
  [ "$(uname -sm)" = "Darwin arm64" ] || { echo "The voice agent needs an Apple Silicon Mac. Run ./setup.sh for the voice only."; exit 1; }
  EXTRA="[talk]"
fi
if ! command -v espeak-ng >/dev/null; then
  if command -v brew >/dev/null; then echo "Installing eSpeak NG with Homebrew..."; brew install espeak-ng
  else echo "Install eSpeak NG first (Linux: sudo apt install espeak-ng; Mac: install Homebrew from https://brew.sh, then: brew install espeak-ng)."; exit 1; fi
fi
if command -v uv >/dev/null; then
  [ -d .venv ] || uv venv -q --python 3.12 .venv; uv pip install -q --python .venv/bin/python -e ".$EXTRA"
else
  PY=; for p in python3.12 python3.11 python3.13 python3.10 python3; do
    command -v $p >/dev/null && $p -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))' && { PY=$p; break; }; done
  [ -n "$PY" ] || { echo "Install Python 3.10 to 3.13, or uv (https://docs.astral.sh/uv)."; exit 1; }
  [ -d .venv ] || $PY -m venv .venv; .venv/bin/python -m pip install -q -e ".$EXTRA"
fi
echo "Downloading the voice and making a test clip..."
.venv/bin/malayalam-speak --text "നമസ്കാരം, സുഖമാണോ?" --output speech.wav
if [ -n "$EXTRA" ]; then echo "Downloading Bodhan and Gemma. This can take a while..."; (cd agent && ../.venv/bin/python -c "import bodhan, talk; from huggingface_hub import snapshot_download as d; bodhan.model_folder(); d(talk.LLM)"); fi
echo "Done. Listen to speech.wav, or run: ./speak.sh \"ഇന്ന് നല്ല മഴയാണ്.\""; [ -z "$EXTRA" ] || echo "To talk to it, run: ./talk.sh"
