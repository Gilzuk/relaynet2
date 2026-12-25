#!/usr/bin/env bash
# Full run on 4 cores. Needs python3 with numpy, scipy, torch, matplotlib, and g++.
set -euo pipefail
cd "$(dirname "$0")"
python3 checks.py
python3 train.py 10 5 15 4 6 3 7
python3 calibrate.py 3 4 5 6 7
for s in 10 5 15; do python3 evaluate.py uncoded $s; done
for s in 5 3 4 6 7; do python3 evaluate.py coded $s; done
python3 analyse.py
python3 cost.py
python3 plot.py
python3 manifest.py
