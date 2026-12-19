# Compact Neural Equalization and Decoding in Nonlinear Two-Hop Links

**Current IEEE manuscript** · [CA02, FR1/FR2, adaptive NLMS and QoS, R2](RelayNet_IEEE_R2_CA02_FR1_FR2_NLMS_QoS.pdf) · 16 pages · 18 December 2026

[Supplement R2](RelayNet_IEEE_R2_Supplement.pdf) · 32 pages. Run `bash build_R2.sh` in this directory with the supplied bibliographies.

[Latest PDF](main.pdf) and the named snapshot above are identical at release. See the [experiment history](EXPERIMENTS.md) and [replication guide](REPRODUCE.md). This article is maintained separately from the thesis.

`main.tex` is an IEEE Open Journals manuscript (two columns) built from
the M.Sc. thesis *Deep Learning Architectures for Two-Hop Relay Communication* and the later
decision-feedback study (`supplementary/dfe_study/`). `supplementary.tex` is its Supplementary
Material: the thesis-level detail the paper summarizes. `main.pdf` and
`supplementary.pdf` are the compiled documents.

## Saturation and training-seed analyses

Run `python paper/ieee/secondary.py` from the repository root with NumPy, SciPy, pandas and Matplotlib to regenerate the original secondary tables and saturation sweep. The source CSVs are the two review_checks_part files under supplementary/dfe_study at ee3b7554. Compile both documents as below. The generated tables and vector figures are included for builds without Python.

The fixed-effective-SNR figure uses the 200 existing blocks per setting. The paired difference in panel (b) is retrained MLP minus nonlinear DFE, opposite the sign of the last column in the original saturation table. The intervals describe variation across blocks conditional on fitted networks. The follow-up study is separate. Run python supplementary/dfe_study/make_review2_assets.py to regenerate its plots and tables from the archived CSVs and summary. The study comes from 529f4a20. In the merged version integer error totals identify a tie in block 267 at A=0.45. The corrected S2 sign test uses 843 of 999 non-tied blocks. The 20 PyTorch pairs include the initial three seeds. Keep them separate from the 20 NumPy transfer pairs.

## Structure, 18 December 2026

The main paper isolates the contribution of learned feedback, then tests the limits of the comparison. Section VIII evaluates acquisition and a separate standalone coded receiver. The supplement includes the secondary studies and detailed online protocol. See [FOCUSED.md](../../supplementary/dfe_study/transfer200/FOCUSED.md) for replication, including the per-SNR results and service targets.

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
samples per seed in `RelayNet_Composite_DFE.py`, `review_checks.py`); for `supplementary.tex`:
`0.95` and `1.05` (widths).

Since the second merge (2026-12-18) the script also reads `transfer200/*.tex` and the summary
CSVs of `transfer200/`. Against `d30bd82c` it then leaves 34 numbers of `main.tex` unmatched, all
checked by hand: percentages and dB values that the CSVs hold at higher precision (`18.8`, `22.9`,
`8.4`, `22.89`, `8.34`, `8.37`, `72.63`, `2.29`, `9.12`, `8.88`, `22.73`, `22.7`, `35.8` from
`summary.csv`, `gain_decomposition.csv`, `snr_savings.csv`, `cascade_summary.csv` and
`viterbi_summary.csv`); the profile means `0.12421` and `0.15792` (means over the eight profiles of
`mobile_summary.csv` at 10 dB for V4 at 70 Hz and Slice+P at 300 Hz); the CPU medians `21.3` and
`216.8` (`stress_timing.csv`); counts and seeds (`180`, `180,000`, `40,000`, `4101`, `4300`,
`11,22`, `1,024`, `160,000`); the widths and taps listed above; and the commit hashes (`446435`,
`74`, `3008`, `36209465`, `856`, `529`).

`python provenance_audit.py` passes on this branch.

## Build

```bash
cd paper/ieee
pdflatex supplementary && pdflatex main && bibtex main && bibtex supplementary
pdflatex main && pdflatex supplementary && pdflatex main && pdflatex supplementary
```

Use IEEEoj.cls (2020-06-19 v1.0) from the IEEE Open Journals template for the main article. R2 uses IEEEoj for both documents. `refs.bib` is main's
`thesis/chapters/references.bib`, unchanged, followed by the entries added for this version
(the thesis itself, the repository, the DFE manuscript, Belfiore-Park, Qureshi, Rapp, Adam,
Widrow-Hoff), and for the review revision Meta-ViterbiNet, the Bayesian DFE (Chen, Mulgrew and
McLaughlin), the neural DFE of Siu, Gibson and Cowan, model-based deep learning (Shlezinger et al.),
model-driven deep learning (He et al.) and Benedetto-Biglieri on nonlinear equalization.

## Open points for the authors

- Verify the acknowledgment and AI disclosure before submission.
- Still open after the six channel shifts: unequal per-hop
  SNR, a ViterbiNet baseline and hardware evaluation of the coded receiver. The hybrid-DFE archive on
  `chatgpt/hybrid-dfe` is incomplete and was not used.
- No e-mail addresses are given.
- The DFE manuscript is cited as unpublished; replace it once it has a public version.


## Independent training draws and channel shifts

The reference transfer study uses 200 NumPy training pairs crossed with 200 test blocks at four SNRs. See ../../supplementary/dfe_study/transfer200/README.md for the expanded study. The original 20 pairs are retained for the separate mobility and tracking experiments.

The dynamics experiments use the transfer directory's dynamics.pdf and memory_rows.tex and mobility_rows.tex. See the transfer README for the two simulation protocols and the numerical checks.

The supplement reports the paired continuous phase experiment and the separate matched mobility fits. The scripts and weights live in supplementary/dfe_study/transfer. Run tracking_report.py in that directory to regenerate phase_tracking.pdf and the table rows.

## Focused decision-feedback revision

Study D2 is the NumPy replication. The main article compares matched feedback inputs, states a conditional saturation penalty bound and shows the reference BER bounds. The supplement covers pilot sweeps, mobility, held-out profiles, the evidence summary, crossed bootstrap checks and the genie derivation. See ../../supplementary/dfe_study/transfer200/README.md for raw count formats and instructions. The original four-point transfer grid and enlarged reference sweep have different block budgets at 20 dB.

## Second review (2026-12-16, second round)

(History. The focused rewrite of 2026-12-17 later dropped Corollary 1 and moved the ablation, tests
and tail tables to the supplement; the experiments below are unchanged.)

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

## Second merge with `chatgpt/ieee-saturation-revision` (2026-12-18)

The other branch kept revising after the first merge (`6a51148b`) and produced the focused 14-page
manuscript with the 200-run Study D2 follow-ups (`8fbdef00` to `13b0bb41`). Merge `c3c259e5` takes
that branch's text, supplement and corrected `review_checks_2.py` (exact tie in block 267 at
A = 0.45: MLP lower in 156 blocks, 1 tie; S2 uses 843 of 999). The first merge's text, Corollary 1
included, is superseded. Every headline number of the new text was checked against the committed
CSVs before merging (Viterbi 35.8% and its interval, 0.24 dB [0.209, 0.265], 22.89% x 0.3645,
191/200, the genie bound, 22.73%). Follow-up commit, after an internal review of that version:

- Table X gains PC-MLP, PC-MLP + feedback and Study D2's four-state nonlinear Viterbi (11 real
  multiplications per symbol: one projection, eight squared residuals against branch amplitudes set
  once per block, one differential product; counted from `transfer200/nonlinear_viterbi.cpp`), and
  the "Trellis arithmetic" paragraph compares it with the learned DFE (171) and reports the CPU
  medians (21.3 against 216.8 ns per symbol; tracking Viterbi against the adaptive I/Q receiver,
  2.2 times slower at nine taps). The thesis's coded-study crossover (eq. 13, 6.70 taps) moved to
  Supplementary Section S4.
- Exploratory labels where `transfer200/README.md` already says so: the required-SNR
  interpolation, the extended sweep, Section VII-F (cascades, Viterbi, imperfect CSI) and the
  eight-profile mobility; two words in the abstract.
- Data availability lists the commits of every follow-up and says they hold scripts and results
  together. The unpublished manuscript reference (`ZukermanDFE2026`) is no longer cited.
- The 20 dB seven-digit estimates moved to Supplementary Section S12; `dB` and `Studies` no longer
  hyphenate; "damped" became "fixed" in Table VII; "compresses" became "shrinks"; Study D2's network
  is named as the learned DFE.
- Figures: DejaVu Sans throughout (Figs. 3 and 6 and the supplement's DFE-study figures were
  serif), the shared mapping blue = learned, orange = family-based, gray = exact-channel references
  in Fig. 4, and an amber RS2 in Fig. 11. All CSV and TeX outputs of the regenerated scripts were
  byte-identical; `provenance_audit.py` records each reviewed pair.
- Figs. 4 and 11 were first regenerated in Inter, the container's Matplotlib default, embedded as
  OpenType CFF; some PDF viewers garble that text (`pdffonts` reports "Mismatch between font type
  and embedded font file"). `secondary.py` and `mobile_report.py` now pin DejaVu Sans; no figure in
  either PDF uses Inter, and `pdffonts` reports no mismatch.
- `provenance_audit.py` has REGISTRY rows for every `transfer200` script and `transfer/heldout.py`;
  `check_numbers.py` reads the `transfer200` rows and CSVs.

Not done (author decisions): the framing of the Viterbi result in the introduction and
contributions, a citation and licence check for the IIoT measurement data, moving Section VII-G to
the supplement, and a responsibility sentence in the AI disclosure.

## Third merge with `chatgpt/ieee-saturation-revision` and the streaming trials (2026-12-19)

Merge `c24c566a` brings in the author's refocused IEEE OJ article (R1 `ca42e5e0`, R2 `00431e08`,
"Compact Neural Equalization and Decoding in Nonlinear Two-Hop Links") as the base, as in
`c3c259e5`: its `main.tex`, `supplementary.tex`, `secondary.py` and `relay_comparison.pdf`; both
sides' `refs.bib` entries; this branch's DejaVu Sans pin of the mobility figure. Build with
`bash build_R2.sh` (pdflatex, three rounds, both documents).

The streaming trials of `supplementary/dfe_study/streaming/` (record: `VERIFY.md`) are then added as
another set of trials: main Section X-B "Streaming trials with counted operations" with Table 14
(eight tuned receivers at 14 dB), one sentence in the conclusion, the AI disclosure and data
availability; Supplementary Section S25 with Tables S40 (counted-operation processor speed) and S41
(paired differences against DFE-22) and Fig. S22 (tuned SNR sweep). Every number of the new text is
a macro of `figures/stream_values.tex`, which `supplementary/dfe_study/streaming/paper_assets.py`
writes from the committed CSVs together with the table rows and the figure. R2's own streaming
paragraph and Table S37 (one host run) are kept; the new section qualifies them with ten repeated
runs on a second host and counted operations. The abstract is unchanged. 17 + 34 pages (R2: 16 + 32).
`check_numbers.py` predates R2 and does not read the R1/R2 data, so it lists most R2 numbers as
unmatched.

## Research web page (2026-12-19)

`docs/index.html` is a static page for this article, for GitHub Pages with the source set to the
`docs/` folder. It is generated: edit `site/template.html` and run
`python paper/ieee/site/build_site.py`, which copies the abstract and keywords from `main.tex`, the
streaming numbers from `figures/stream_values.tex` and the rows of Table 14 from
`figures/stream_table.tex`, renders five figures to PNG and copies `main.pdf` and
`supplementary.pdf` to `docs/paper/`. The build fails if the page text quotes a number that
`main.tex`, `supplementary.tex` or the two generated files do not contain. After rebuilding the
paper, rebuild the page in the same commit; `python paper/ieee/site/build_site.py --check` exits 1
when `docs/` lags the paper, its figures or the template. Links to repository files and the clone
command point at the branch `REF` in `build_site.py` (now `claude/porting-md-file-l6xzsr`, which
Pages serves); set it to `main` and rebuild once the paper is merged and Pages serves `main`.
