# IEEE journal paper: "When Does Learning Improve Two-Hop Relaying?"

`main.tex` is an IEEEtran journal manuscript (two columns, 15 pages including references) built from
the M.Sc. thesis *Deep Learning Architectures for Two-Hop Relay Communication* and the later
decision-feedback study (`supplementary/dfe_study/`). `supplementary.tex` is its Supplementary
Material (10 pages): the thesis-level detail the paper summarizes and the memory, mobility and
phase-tracking detail of the second implementation. `main.pdf` and
`supplementary.pdf` are the compiled documents.

## Saturation and training-seed analyses

Run `python paper/ieee/secondary.py` from the repository root with NumPy, SciPy, pandas and Matplotlib to regenerate `figures/secondary.tex` (the `\sec...` macros), `seed_rows.tex`, `sat_rows.tex` and the figures `saturation_sweep.pdf` (Fig. 7 of the merged paper), `block_tail.pdf` and `relay_comparison.pdf` (the last two and the two row files are not used by the merged paper; Fig. 8 and Fig. 5 come from `make_review2_assets.py` and `make_review_assets.py`). The source CSVs are the two review_checks_part files under supplementary/dfe_study at ee3b7554. Compile both documents as below. The generated tables and vector figures are included for builds without Python.

The fixed-effective-SNR figure uses the 200 existing blocks per setting. The paired difference in panel (b) is retrained MLP minus nonlinear DFE, opposite the sign of the last column in the original saturation table. The intervals describe variation across blocks conditional on fitted networks. Seed-level contrasts, the exact-tap comparison interval and the tail analysis are exploratory. No new simulation draws or training runs were added.

## Structure (revision of 2026-12-16, after an external review)

The review asked for the contribution to be framed as *when* learning helps, with the DFE result
central rather than an added baseline, and for a 12-13 page TCOM/TMLCN-style layout. The paper now
has: I Introduction; II Related Work, with a positioning table (ViterbiNet, Meta-ViterbiNet, neural
and Bayesian DFEs, AF-gain learning); III System Model, with a table of the information each
detector uses; IV Analytical Insights (relay/second-hop decomposition
$P_{E2E}=P_2+(1-2P_2)P_R$, the zero-threshold floor, Proposition 1 on the exact DFE threshold under
saturation, and distortion versus power loss); V Relay Architectures; VI Experimental Protocol
(Study T = thesis implementation, Study D = re-implementation; pre-specified tests, Holm
correction); VII Numerical Results (memoryless sanity check, fixed ISI, random composite channel,
saturation and low SNR); VIII Complexity and Decision Delay; IX Discussion and Conclusion.

Moved to the supplement, text unchanged from commit `5ed1496b` apart from cross-references:
the full memoryless comparison (relay table, canonical figure and table, size sweep, Hybrid,
16-QAM), coded block DF, the fixed-channel controls with the linear-equalizer and sequence-model
tables, the latency and memory tables, the remaining DFE-study tables and figures, the composite
chain figure, and the thesis's research questions and hypotheses. The two documents cross-reference
each other with `xr-hyper` (prefixes `S-` in the paper and `M-` in the supplement), so build both.

New Study-D content comes from `supplementary/dfe_study/review_checks.py` (protocol committed in
`446435a2` before the run; results in `d7027cbf`) through `make_review_assets.py`, which writes
`review_values.tex` (macros `\rv...`), `tab_review_composite.tex`, `tab_review_saturation.tex` and
`fig_review_relay.pdf`. T4 and T8 came out against their pre-specified direction and T9 is
unresolved; the paper reports them as not supported.

## Second review (2026-12-16, second round)

The second review asked for four experiments (10-20 training seeds, 1,000 new blocks under strong
saturation, unseen channel families, an ablation) and a list of wording fixes. The experiments are
`supplementary/dfe_study/review_checks_2.py` (protocol and self-check committed in `58f57a51`
before any new block was drawn; results in `856bcc5a`), whose outputs `make_review2_assets.py`
turns into `review2_values.tex` (macros `\rb...`), `tab_review2_{tests,ablation,tail,ood}.tex`
and `fig_review2_{seeds,tail}.pdf`. Fifteen pre-specified tests, Holm-corrected; all new blocks.

- **Seeds (E1).** Over 20 seeds PC-MLP + feedback is below its paired LS DFE by -0.00261
  [-0.00350, -0.00171]; 17 seeds resolved lower, 2 unresolved (66, 209), 1 resolved higher (154).
  The earlier sentence "one of [three networks] is no better than the LS DFE" compared one network
  with the LS DFE's three-seed mean; paired by seed all three are better. It is replaced.
- **Equivalence (E2, E3; TOST, delta = 5e-4).** Analytic and fixed DFE: equivalent. PC-MLP +
  feedback and the exact-tap nonlinear DFE: not shown, because the 20-seed learned receiver is lower
  by 0.00043 [-0.00060, -0.00026]; the paper no longer says "matches" or "level with".
- **Ablation.** Phase compensation gives 92% of the MLP-IQ -> PC-MLP gain; the symbol target with
  differential decoding and the removal of the biases raise the BER slightly.
- **Tail (S1-S4).** At A = 0.45 and fixed effective SNR the retrained MLP has the lower mean,
  CVaR10 and outage, while the nonlinear DFE is lower in 843 of 1000 blocks; the mean advantage is
  smaller than on the first 200 blocks.
- **Unseen families (G1-G4).** No detector is robust; orderings reverse in G2 (negative tap) and,
  for the fixed DFE against MLP-IQ, in G4 (A = 0.8).

Text fixes: abstract adapted from the reviewer's draft, five index terms, $u_k$ as the full
amplifier input and $P_A=\mathbb E g_A(u_k)^2$, Proposition 1's assumptions stated, Corollary 1
(Walsh-Hadamard expansion; the cubic coefficient for four taps is computed in
`make_review2_assets.py`), LS fitted by least squares rather than Adam, previously used versus new
blocks, "= MLSE" removed from Fig. 5, absolute BERs in Table VIII, the equal-SNR exception, the
outlook and the data-availability commits. The novelty check of Proposition 1 was a literature
search that found no statement of it; the paper says so without claiming priority for the
expansion itself.

## Merge with `chatgpt/ieee-saturation-revision` (2026-12-17)

That branch revised the paper from the same base (`ee3b7554`) in parallel with the second-review
revision: secondary analyses of the first review checks (`secondary.py`), and a second, NumPy
implementation with 20 paired training runs, six frozen channel shifts, a memory and multipath
Doppler grid, continuous blind phase tracking and refits on mobility data
(`supplementary/dfe_study/transfer/`, protocols committed before each run). The merge keeps both
studies and drops nothing numerical:

- Before merging, every number in that branch's text was checked against its CSVs, and its analysis
  scripts were rerun here (`verify.py`, `analyze.py`, `check_dynamics.py`, `dynamic_summary.py`,
  `check_tracking.py`, `tracking_report.py`, `secondary.py`): all CSV and TeX outputs reproduced
  byte-identically and all self-checks passed. The figures differ only in font rendering (a newer
  Matplotlib), so the committed figures were kept.
- Base text: the second-review revision (Proposition 1 with its assumptions, Corollary 1, the
  ablation, the 20-seed check E1, the TOST tests, the 1,000-block tail analysis and the unseen
  families G1–G4). Where the two revisions overlapped, the pre-specified analysis is primary and the
  secondary one is cited through its macro: the three-seed paired table and the 200-block tail
  figure are replaced by E1 and Fig. 8, and the exploratory "cannot isolate phase compensation" and
  "no equivalence margin was specified" are superseded by the ablation and E2.
- Added from that branch: the saturation sweep figure with the frozen MLP (Fig. 7) and the caveat
  that retraining also changes the training-SNR convention; the 16-QAM wording ("five of six joint
  classifiers within 0.0019 of DF; none with a resolved advantage"), which matches the thesis; the
  second implementation as Sections VII-E to VII-G (Table X, Figs. 9 and 10; the memory and
  mobility figure moved to Supplementary Fig. S7 to keep the paper at 15 pages); and its limitations
  and outlook.
- Corrected while merging: the sentence "a relay BER of 0.00440 against at least 0.01201 for every
  symbol-wise detector" was wrong, since the nonlinear DFE with exact taps reaches 0.01171 (true
  phase) and 0.01197 (blind phase); it now lists the four relay BERs.
- New macros `\rbSeedRel` (7.0, the relative reduction of the 20-seed mean in E1) and
  `\rbSeedsNegPoint` (18 seeds with a negative point estimate) in `make_review2_assets.py`.
- `check_numbers.py` now also reads the transfer directory's generated rows, `figures/*.tex`, and
  the transfer CSVs up to the paper's rounding. Unmatched in `main.tex`, all explained: `9.1`
  (0.036429 → 0.033117 in `transfer/summary.csv`, a 9.09% reduction), `4101` and `4120` (seeds in
  `transfer/PROTOCOL.md`), `36.101` (3GPP TS number), `2.7` and `162` (km/h at 2 GHz for 5 and
  300 Hz), `127` (the 128-sample window in the tracker equation), `3620946` (a commit hash), plus
  the earlier `1,0.5`, `160,000`, `3.5`, `0.95`, `446435` and `856`. In `supplementary.tex`, beyond
  `0.95` and `1.05`: the ETSI document numbers, path delays (410, 2510, 5000 ns), lag 2000, the
  test seeds 28100000–28100199, the tap vector entry `0.50`, 180,000 training examples and batch
  1,024, all constants of `mobility.py`, `memory.py` and `refit.py`.
- `provenance_audit.py` has REGISTRY rows for every script of the second implementation and for
  `secondary.py`.

## Where the numbers come from

- **Thesis results** are quoted from the thesis on **`origin/main`**, the authoritative branch for
  `thesis/chapters/**` (commit `d30bd82c`, 2026-10-17). The chapters on this feature branch date
  from 2026-09-03 and are out of date: main later corrected the AF normalization, the coded study
  (matched metric), the unknown-ISI table and penalties, the pilot and blind results, the MMSE
  table and the cost arithmetic. Nothing in `thesis/` or `results/` on this branch is modified.
- **Figures** in `figures/` are copied byte-for-byte from main's `results/` (git blobs as listed):

  | file | blob | last changed on main |
  |---|---|---|
  | `canonical_qpsk_rayleigh_ci.png` | `afbda30` | `6cedb148`, 2026-10-12 |
  | `e6_unknown_channel.pdf` | `11403d5` | `b7ca2e6f`, 2026-09-17 |
  | `e6_composite.pdf` | `2b21f45` | `b7ca2e6f`, 2026-09-17 |
  | `e6_partial_short_blocks_overhead.png` | `5fcb2e2` | `b7ca2e6f`, 2026-09-17 |
  | `e6_blind.png` | `9adc64f` | `b7ca2e6f`, 2026-09-17 |

  The branch's own `results/` copies of these figures differ from main's and are no longer on the
  `\graphicspath`.
- **Figures the talks added** are redrawn for the paper by `python paper/ieee/make_figures.py`
  (run from the repository root), which also writes `figures/figure_values.tex`, the numbers the
  paper quotes from them, as macros. It asserts each one against the value the decks and the
  thesis print, and reruns byte-identically.

  | file | talk slide | reads |
  |---|---|---|
  | `fig_chain.pdf` | V32 slide 6, seminar slide 11 | `supplementary/seminar/seminar_constellations.json` (one seeded realization; illustration, not BER data) |
  | `fig_levels.pdf` | V32 slides 20, 24-25 | nothing: the noiseless levels for the layer-2 and fixed-composite taps and the Rapp law |
  | `fig_pilot_sweep.pdf` | seminar slide 18, V32 slide 30 | `e6_unknown_channel_results/e6_partial_ported_results.npy` (thesis Fig. 6.5(a); same blob on main), all six budgets with 95% intervals |

  `fig_pilot_sweep.pdf` replaces the thesis's pilot-budget panel, which showed intervals at 5 and 10
  pilots only.
- **DFE results** are not typed in: the paper `\input`s `supplementary/dfe_study/paper/paper_values.tex`,
  `values.tex` and the generated `tab_*.tex`, and includes its `fig_*.pdf`, all written by
  `supplementary/dfe_study/make_paper_assets.py` from committed data. This is still the latest
  complete DFE run: main does not contain `supplementary/dfe_study`, and the
  `chatgpt/hybrid-dfe` branch adds only a partial import (`supplementary/hybrid_dfe_study/`) whose
  own status file says not to run or cite it.
- The DFE study re-implemented and retrained every detector, the MLP included, so its numbers are
  comparable with one another but not with the thesis tables. The paper keeps them apart as Study T
  (thesis) and Study D (re-implementation); the supplement still marks Study-D material with a dagger.

### The 16 dB MLP cell

The paper quotes the thesis value $1.20\times10^{-7}$ (36 errors in $3\times10^{8}$ bits, three
checkpoints at $10^{8}$ bits each) from
`e6_unknown_channel_results/codex_isi_fixed_budget_validation.json` on main. Main also holds two
larger fixed-budget runs of the same cell, `results/rare_event_fixed_budget_16db.json`
(443 errors in $3\times10^{9}$ bits, $1.48\times10^{-7}$) and its replicate
(428 errors, $1.43\times10^{-7}$). The thesis does not quote them, but main's provenance ledger
(`memory-bank/table_provenance.md`, `provenance_audit.py`) names them as the data for this cell.
All three runs agree within the thesis's descriptive across-checkpoint interval
($\pm2.37\times10^{-7}$), so no conclusion changes; the paper keeps the thesis value.

## Checking

`python paper/ieee/check_numbers.py [ref [file ...]]` (run from the repository root; `ref` defaults
to `origin/main`, the files to `main.tex` and `supplementary.tex`) reads the thesis chapters with
`git show <ref>:thesis/chapters/*.tex` and the DFE values from the working tree, then lists every
number that does not appear verbatim in those sources. Against `d30bd82c` it reports, for
`main.tex`: `3.5` (`\tabcolsep`), `0.95` (table-footnote width), `0.325` (minipage width),
`1,0.5` (the midpoint taps $(1,0.5,0.35)$ of the ranges $\mathcal U[0.3,0.7]$ and
$\mathcal U[0.2,0.5]$) and `160,000` (Study D's composite training set, 53,334 + 53,333 + 53,333
samples per seed in `RelayNet_Composite_DFE.py`, `review_checks.py`), and `446435` and `856`
(the commit hashes `446435a` and `856bcc5` in the data-availability section); for `supplementary.tex`:
`0.95` and `1.05` (widths).

`python provenance_audit.py` passes on this branch and on main.

## Build

```bash
cd paper/ieee
pdflatex supplementary && pdflatex main && bibtex main && bibtex supplementary
pdflatex main && pdflatex supplementary && pdflatex main && pdflatex supplementary
```

Needs the IEEEtran class (`texlive-publishers`). `refs.bib` is main's
`thesis/chapters/references.bib`, unchanged, followed by the entries added for this version
(the thesis itself, the repository, the DFE manuscript, Belfiore-Park, Qureshi, Rapp, Adam,
Widrow-Hoff), and for the review revision Meta-ViterbiNet, the Bayesian DFE (Chen, Mulgrew and
McLaughlin), the neural DFE of Siu, Gibson and Cowan, model-based deep learning (Shlezinger et al.),
model-driven deep learning (He et al.) and Benedetto-Biglieri on nonlinear equalization, and for
the second review O'Donnell's *Analysis of Boolean Functions* (Corollary 1).

## Open points for the authors

- Single author; whether the acknowledgment thanks both supervisors or only Dr. Khina is still open.
- Not done from the reviews' experiment lists: unequal per-hop SNR, a ViterbiNet baseline and
  measured CPU runtime. The hybrid-DFE archive on
  `chatgpt/hybrid-dfe` is incomplete and was not used.
- No e-mail addresses are given.
- The DFE manuscript is cited as unpublished; replace it once it has a public version.


## Independent training draws and channel shifts

Section VII includes 20 additional matched fits on 200 new shared blocks per condition. See ../../supplementary/dfe_study/transfer/README.md for regeneration. The table and vector plot are supplied in that directory. Build from the complete branch to retain the relative paths.

Section VII-F and Supplementary Section S8 use the transfer directory's dynamics.pdf and memory_rows.tex and mobility_rows.tex. See the transfer README for the two simulation protocols and the numerical checks.

Section VII-G and Supplementary Section S9 report the paired continuous phase experiment and the separate matched mobility fits. The scripts and weights live in supplementary/dfe_study/transfer. Run tracking_report.py in that directory to regenerate phase_tracking.pdf and the table rows.
