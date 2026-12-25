#!/usr/bin/env bash
# Full run on 4 cores. Needs python3 with numpy, scipy, torch, matplotlib, and g++.
set -euo pipefail
cd "$(dirname "$0")"
python3 checks.py
python3 train_receivers.py 0 1 2 3 4
for s in seltrain selval test; do python3 evaluate.py $s 10 0; done
for snr in 5 15; do for s in seltrain selval test; do python3 evaluate.py $s $snr 0; done; done
for fit in 1 2 3 4; do for s in seltrain selval test; do REPLICATES=0 python3 evaluate.py $s 10 $fit; done; done
printf '%s\n' "10 0" "5 0" "15 0" "10 1" "10 2" "10 3" "10 4" | xargs -P 4 -L 1 python3 train_selector.py
python3 final_eval.py
python3 positive_control.py
python3 posthoc_15db.py > ../logs/posthoc_15db.txt
python3 plot.py
echo ALL DONE
