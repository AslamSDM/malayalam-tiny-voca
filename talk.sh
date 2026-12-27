#!/bin/bash
cd "$(dirname "$0")"; exec .venv/bin/python agent/talk.py "$@" 2> >(grep -v -i "scikit\|torch version\|warning\|n_bits" >&2)
