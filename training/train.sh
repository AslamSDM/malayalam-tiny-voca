#!/bin/bash
# Train the voice on Apple Silicon (MPS) or, with DEVICE=cuda, on an NVIDIA GPU.
#   training/train.sh data        download and prepare the dataset (2.7 GB download, about 7 GB in all)
#   training/train.sh run 40000   train to that step; run it again to resume
set -e; cd "$(dirname "$0")/.."; PY=${PY:-.venv/bin/python}; export PYTHONPATH=src PYTHONUNBUFFERED=1
case "$1" in
data)
  $PY -c "from huggingface_hub import snapshot_download as d; d('Hansda/malayalam-maya2-jahnavi-20h', repo_type='dataset', local_dir='data/ml20h')"
  for f in data/ml20h/data/*.parquet; do $PY training/prepare_ml.py features "$f"; done
  $PY training/prepare_ml.py join; $PY training/refine_align.py; $PY training/check_data.py ;;
run)
  RUN=${RUN:-runs/ml}; R=(); [ -f "$RUN/last.pt" ] && R=(--resume "$RUN/last.pt")
  KEEP=(); command -v caffeinate >/dev/null && KEEP=(caffeinate -i)   # keep the lid open: closing it still sleeps the Mac
  ${KEEP[@]+"${KEEP[@]}"} $PY -m tiny_voca.train --config training/config_ml.json --device "${DEVICE:-mps}" --output "$RUN" \
    --train data/ann/train.jsonl --validation data/ann/validation.jsonl --no-preload \
    --batch-frames 2400 --max-batch 10 --validation-size 24 --lr-half-life 60000 --reuse-wave-gradient \
    --gan-start 8000 --save-every 1000 --keep-every 5000 --log-every 100 --max-seconds 86400 --steps "${2:-40000}" ${R[@]+"${R[@]}"} ;;
*) sed -n 2,4p "$0"; exit 1 ;;
esac
