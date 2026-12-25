# M1: matched-family pilot-only receiver selection

**Result:** with matched training, the trellis at both nodes (TT) is the best choice in all 12 channel families, and a pilot-only selector adds nothing at 10 dB. See `PROTOCOL.md` for the design, committed in d0ed29af before any test block was scored.

## Validated (prespecified; 10 dB per hop, 24,000 test blocks, 48 million scored bits)

| Comparison | BER | Reference BER | Absolute difference [95% CI] | Relative [95% CI] |
|---|---|---|---|---|
| Selector minus best fixed (TT), primary | 0.019927 | 0.019927 | 0 [0, 0] | 0% [0, 0] |
| Selector minus per-block oracle | 0.019927 | 0.019808 | +1.19e-4 [1.12e-4, 1.26e-4] | +0.60% [0.57, 0.63] |
| Per-block oracle minus best fixed (TT) | 0.019808 | 0.019927 | -1.19e-4 [-1.26e-4, -1.12e-4] | -0.60% [-0.63, -0.56] |

The selector chose TT in all 24,000 blocks, so the first interval has zero width: it describes identical decisions, not high precision. BER of the fixed combinations: TT 0.019927, TN 0.026915, NT 0.026989, NN 0.033829. Intervals are conditional on the fitted models.

## Exploratory

- **Noise luck explains the oracle's gain.** The channel oracle, which picks by errors over 4 other frames on the same channels, is 0.06% [0.05, 0.08] *worse* than TT at 10 dB. No systematic per-channel advantage for the neural DFE was found.
- **Four more receiver fits (10 dB):** the joint selector chose TT in every block each time. Oracle gain 0.59% to 0.83%.
- **5 dB:** the selector again always chose TT (BER 0.216771); oracle -0.65%.
- **15 dB: the joint selector is worse than TT**, 3.75e-4 against 3.42e-4, +9.6% [8.9, 10.4]. This is a training failure. Long-memory blocks carry about ten times more errors, and in the first epoch they push the probability of TT in the L = 3 families towards zero, where the policy-gradient loss can no longer recover it (`logs/posthoc_15db.txt`). Validation already showed it (3.73e-4 against 3.41e-4), so a rule that falls back to the fixed choice when validation does not improve would have returned TT. The protocol had no such rule, and the result is kept. The local selector and the selector with the family label chose TT in every block.
- **15 dB oracle:** -10.7% [-11.4, -10.0], but the channel oracle is 3.4% worse than TT.
- **Positive control (synthetic):** with T and N error counts exchanged in the L = 7 families, the same training code picks the right group in 99.8% of blocks and lowers BER from 0.02556 to 0.01996 (family lookup 0.01993). The selector can switch when switching pays.

## Limits

- Both receivers know the channel family. Mismatched or unknown families, where the neural DFE might earn its place, are not tested.
- One neural size (12 tanh units), one pilot length (200), one amplifier (A = 1.2), hard forwarding, uncoded bits. Trellis cost grows as 2^L and is not charged here.
- The adaptation step was chosen at 10 dB and reused at 5 and 15 dB.
- These are new two-hop nonlinear links. The numbers are not comparable with `transfer/memory_summary.csv`, whose second hop is flat Rayleigh.

## Files

| Path | Contents |
|---|---|
| `config.json`, `PROTOCOL.md` | settings, seeds, design |
| `scripts/` | `run_all.sh` runs everything (about 30 minutes on 4 cores); `checks.py` tests the generator, both receivers and the pilot-only property |
| `checkpoints/` | 12 trellis tables and 12 neural DFEs per fit (fits 0 to 4), selectors |
| `features/` | pilot features keyed by family and block. Fits 1 to 4 are not committed; `evaluate.py` regenerates them and their hashes are in `manifests/` |
| `counts/` | relay and end-to-end errors per block and combination, oracle, replicate counts, selector choices |
| `results/` | `ber_summary.csv`, `contrasts.csv` (each row marked validated or exploratory), `per_family.csv`, training tables, figures |
| `logs/`, `manifests/` | loss curves, run log, one manifest per stage with commit, versions, seeds and SHA-256 |

No file exceeds 4 MB, so Git LFS is not used. Ten manifests record `uncommitted_source_changes: true`, including the primary test blocks, because `plot.py` was added while the run was in progress. All scientific scripts and the config used in every stage match the protocol commit d0ed29af by SHA-256.
