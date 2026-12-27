#!/bin/bash
# ./speak.sh "മലയാളം വാചകം" [more options, see --help]   writes speech.wav and plays it on a Mac
set -e; DIR="$(cd "$(dirname "$0")" && pwd)"; T="$1"; [ -n "$T" ] || { sed -n 2p "$0"; exit 1; }; shift
"$DIR/.venv/bin/malayalam-speak" --output speech.wav --text "$T" "$@"
if [ $# -eq 0 ] && command -v afplay >/dev/null; then afplay speech.wav; fi
