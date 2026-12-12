"""Rebuild RelayNet_Composite_DFE_paired.csv from RelayNet_Composite_DFE_raw.csv.

The supplied paired CSV came with no script that writes it. This reconstructs
it from the method stated in the supplement (section S-4): per-block BER is
averaged over the three training seeds, then the paired difference
(method - reference) is taken block by block and given a t interval over the
B = 50 blocks. Run it after RelayNet_Composite_DFE.py.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

O = Path(__file__).resolve().parent
raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else O / 'RelayNet_Composite_DFE_raw.csv'
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else O / 'RelayNet_Composite_DFE_paired.csv'

df = pd.read_csv(raw_path)
df['ber'] = df.errors / df.bits
per_block = df.groupby(['method', 'pilots', 'block']).ber.mean()
B = df.block.nunique()
q = t.ppf(.975, B - 1)

order = [('Blind warm DFE (20 samples)', [0]), ('Blind warm DFE (full block)', [0]),
         ('Warm DFE-LMS', sorted(df[df.method == 'Warm DFE-LMS'].pilots.unique())),
         ('Pilot DFE-LMS', sorted(df[df.method == 'Pilot DFE-LMS'].pilots.unique()))]
rows = []
for method, pilots in order:
    for p in pilots:
        for ref in ['MLP-IQ soft', 'MLP-IQ hard']:
            d = (per_block.loc[(method, p)] - per_block.loc[(ref, 0)]).to_numpy()
            h = q * d.std(ddof=1) / np.sqrt(B)
            rows.append(dict(method=method, pilots=int(p), reference=ref,
                             paired_difference=d.mean(), ci95_low=d.mean() - h, ci95_high=d.mean() + h))
with open(out_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(f'wrote {len(rows)} rows to {out_path}')
