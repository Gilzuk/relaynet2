"""POST HOC follow-ups to small_net.py. Not part of its protocol; written after its results were seen.

Usage: python small_net_posthoc.py WORKDIR

1. DFE22 - DFE46. small_net.py ran a linear DFE with the chosen 22 inputs as a reference for what the
   nonlinearity adds. Its correct-frame rate at 70 Hz came out above the 46-input DFE's. This part
   puts a paired bootstrap interval on DFE22 - DFE46 (correct frames and BER) from the committed
   frames; no receiver is run.
2. Layout F. In the selection (trials 400-599) layouts B and F tied exactly (22266 of 22800 frames);
   the protocol's tie rule chose B. This part runs F on trials 600-2599 to show whether the choice
   between them matters.
Bootstrap: 20000 resamples, seed [20261221, doppler index, comparison index].
Output: small_net_posthoc.csv.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("small_net", HERE / "small_net.py")
sn = importlib.util.module_from_spec(spec)
sys.modules["small_net"] = sn                 # so that Pool can pickle sn.frames
spec.loader.exec_module(sn)                   # uses sys.argv[1] as WORKDIR; its __main__ block does not run

if __name__ == "__main__":
    F, HZ = sn.F, sn.HZ
    old = np.load(HERE / "frames_600_2599.npz")["errors"]          # DFE46, NN94
    small = np.load(HERE / "small_net_frames_600_2599.npz")
    assert list(small["methods"]) == ["NN22", "DFE22"] and tuple(small["layout"]) == sn.LAYOUTS["B"]
    sn.build("F")
    ef = sn.batch(sn.TEST, [("F", 1)])                             # [trial, hz, 1, frame]
    e = np.concatenate([old, small["errors"], ef], 2)              # DFE46, NN94, NN22-B, DFE22, NN22-F
    R = ["DFE46", "NN94", "NN22B", "DFE22", "NN22F"]
    ok = (e == 0).sum(3) / F * 100
    ber = e.sum(3) / (F * 200)
    rows = []
    for h, hz in enumerate(HZ):
        for ci, (a, b) in enumerate([(3, 0), (4, 0), (4, 2)]):
            for metric, v in (("correct_pp", ok), ("ber", ber)):
                x = v[:, h, a] - v[:, h, b]
                lo, hi = sn.boot(x, [20261221, h, 2 * ci + (metric == "ber")])
                rows.append(dict(hz=hz, comparison=f"{R[a]}_minus_{R[b]}", metric=metric, a=v[:, h, a].mean(),
                                 b=v[:, h, b].mean(), diff=x.mean(), ci95_low=lo, ci95_high=hi,
                                 runs_positive=int(sum(x[i:i + 200].mean() > 0 for i in range(0, len(x), 200)))))
    D = pd.DataFrame(rows)
    D.to_csv(HERE / "small_net_posthoc.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 200):
        print(D.to_string(index=False))
