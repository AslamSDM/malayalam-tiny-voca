#!/bin/bash
# web/publish.sh    put the built demo (web/public) on GitHub Pages: one commit on the gh-pages branch, replaced each time
set -e; cd "$(dirname "$0")"; [ -f public/assets/voice.onnx.gz ] && [ -f public/speech/assets/asr.onnx.gz ] || { echo "Run web/build.sh first."; exit 1; }
URL=$(git remote get-url origin); NAME=$(git config user.name); MAIL=$(git log -1 --format=%ae); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cp -R public/. "$T"; touch "$T/.nojekyll"; find "$T" -name .DS_Store -delete; cd "$T"
git init -q -b gh-pages; git add -A; git -c user.name="$NAME" -c user.email="$MAIL" commit -q -m "Browser demo"; git push -q --force "$URL" gh-pages
