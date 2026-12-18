"""Per-frame relay bit errors for trials 600-2599, by batch decoding (no wall clock involved).

Usage: python frame_errors.py WORKDIR

new_seeds.py kept per-trial counts only. The simulated-timing analysis (sim_timing.py) needs to know
which frames are correct. Decisions do not depend on timing: streaming and batch decoding agree
(asserted in run_stream.py and new_seeds.py), and bit errors were identical on every host and run.
This script therefore recomputes the frames with the batch receiver, service.rx, and asserts that
each trial's totals equal new_seeds_trials.csv.gz.

Writes frames_600_2599.npz: errors[trial, doppler, method, frame] (uint16); doppler order 5, 20,
70 Hz; method order DFE, NN2.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
work = Path(sys.argv[1]).resolve()
os.chdir(work)
sys.path.insert(0, str(work))
from factory_link import pair, c, np, pd      # noqa: E402
from compact_factory import switch            # noqa: E402
import service as sv                          # noqa: E402

P, F, IDS, HZ = 4096, 38, range(600, 2600), (5, 20, 70)
switch()
errors = np.zeros((len(IDS), len(HZ), 2, F), np.uint16)
for i, b in enumerate(IDS):
    g = np.random.default_rng([732414, b])
    x = g.choice([-1., 1.], 20000)
    noise = (g.normal(size=20000) + 1j * g.normal(size=20000)) / np.sqrt(2)
    info = np.random.default_rng([77010, b]).choice([-1., 1.], (F, 200))
    pil = x[:P]; fill = x[P + 404 * F:]; t = c.source(info, pil, fill)
    p = np.r_[t[:P], np.zeros(len(t) - P)]
    for h, hz in enumerate(HZ):
        y = c.forward(t, pair(b, 120, 60, hz)[0], noise * 10 ** (-14 / 20))
        for k in (0, 1):
            errors[i, h, k] = (sv.rx(y, p, k, None, P, F) != info).sum(1)
    if (i + 1) % 400 == 0:
        print(i + 1, "trials", flush=True)

ref = pd.read_csv(HERE / "new_seeds_trials.csv.gz")
for h, hz in enumerate(HZ):
    for k, m in enumerate(("DFE", "NN2")):
        r = ref.query("hz==@hz and method==@m").set_index("trial").loc[list(IDS)]
        assert np.array_equal(errors[:, h, k].sum(1), r.bit_errors.to_numpy()), (hz, m, "bit errors")
        assert np.array_equal((errors[:, h, k] == 0).sum(1), r.correct.to_numpy()), (hz, m, "correct frames")
np.savez_compressed(HERE / "frames_600_2599.npz", errors=errors, trials=np.array(IDS), hz=np.array(HZ),
                    methods=np.array(["DFE", "NN2"]))
print("frames match new_seeds_trials.csv.gz for all 2000 trials, 3 Doppler values, 2 receivers")
