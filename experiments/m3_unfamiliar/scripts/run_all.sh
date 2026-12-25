#!/usr/bin/env bash
# Full run on 4 cores, about 35 minutes. Needs python3 with numpy, scipy, torch and g++.
set -euo pipefail
cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 checks.py
for s in 10 15; do python3 prepare.py $s; python3 evaluate.py $s; done
python3 analyse.py > ../results/analysis.txt
python3 plot.py
python3 manifest.py
