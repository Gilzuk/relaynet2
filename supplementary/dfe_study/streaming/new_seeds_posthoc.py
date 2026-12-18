"""POST HOC (not in the new_seeds.py protocol): relay BER and win/loss counts on trials 600-2599.

Added after the replication was read, because the frame metric and the bit error rate disagree at
5 Hz. Reads new_seeds_trials.csv.gz and writes new_seeds_posthoc.csv. Paired bootstrap of the
per-trial BER difference NN2 - DFE, 20,000 resamples, seed [20261219, hz, 7].
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T = pd.read_csv(HERE / "new_seeds_trials.csv.gz")
BITS = 38 * 200
rows = []
for hz, g in T.groupby("hz"):
    e = g.pivot(index="trial", columns="method", values="bit_errors")
    c = g.pivot(index="trial", columns="method", values="correct")
    x = (e.NN2 - e.DFE).to_numpy() / BITS
    lo, hi = np.quantile(np.random.default_rng([20261219, hz, 7]).choice(x, (20000, len(x))).mean(1), [.025, .975])
    top = lambda s: s.sort_values(ascending=False).iloc[:len(s) // 20].sum() / max(s.sum(), 1)
    rows.append(dict(hz=hz, trials=len(e), ber_dfe=e.DFE.sum() / (len(e) * BITS), ber_nn2=e.NN2.sum() / (len(e) * BITS),
                     ber_diff=x.mean(), ber_diff_ci95_low=lo, ber_diff_ci95_high=hi,
                     trials_nn2_fewer_bit_errors=int((e.NN2 < e.DFE).sum()),
                     trials_nn2_more_bit_errors=int((e.NN2 > e.DFE).sum()), trials_tied=int((e.NN2 == e.DFE).sum()),
                     trials_nn2_more_correct_frames=int((c.NN2 > c.DFE).sum()),
                     trials_nn2_fewer_correct_frames=int((c.NN2 < c.DFE).sum()),
                     worst5pct_share_dfe=top(e.DFE), worst5pct_share_nn2=top(e.NN2)))
P = pd.DataFrame(rows)
P.to_csv(HERE / "new_seeds_posthoc.csv", index=False, float_format="%.6g")
print(P.to_string(index=False))
