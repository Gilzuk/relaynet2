# IEEE journal version of the thesis

`main.tex` is a draft IEEEtran journal paper (two columns, 16 pages) condensed from the M.Sc. thesis
*Deep Learning Architectures for Two-Hop Relay Communication*, with the post-thesis
decision-feedback-equalizer (DFE) study (`supplementary/dfe_study/`) added as a marked baseline.
`main.pdf` is the compiled draft.

## Structure

The paper follows the order of the latest talks, defense deck V32 and seminar v11 (private
`relaynet2-defense-notes` repository), which Dr. Khina asked for: one channel at a time, each
saying what changed from the previous channel, what is tested and against whom, without jumping
between methods. After the system model (with the composite first hop drawn stage by stage, V32
slide 6), a table lists every method once and the channels it was compared on (V32 slide 16), and
a ladder table sets out the four channels (V32 slide 14). Sections V-VIII are the channels: (1) flat
Rayleigh with the channel known, with the coded study as "same channel, with a code"; (2) fixed ISI,
with the post-thesis DFE; (3) fixed composite, with the channel 2 -> 3 penalty table; (4) random
composite, with pilots, without pilots and with the post-thesis DFE. Section IX is V32's "each step
changed who leads, and why" table; then cost, discussion (with V32's "what still needs to be
established") and the conclusion ("learning complements model-based relaying; the advantage depends
on channel information"). The DFE results sit inside channels 2 and 4, marked with a dagger, as in
V32. Every number is still from the thesis on main, the DFE study's generated files or
`make_figures.py`; nothing was taken from slide text without finding it there.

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
  | `fig_levels.pdf` | V32 slides 20, 24-25 | nothing: the noiseless levels for the stated taps and the Rapp law |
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
  comparable with one another but not with the thesis tables. The paper keeps them apart and marks
  them with a dagger.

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

`python paper/ieee/check_numbers.py [ref]` (run from the repository root; `ref` defaults to
`origin/main`) reads the thesis chapters with `git show <ref>:thesis/chapters/*.tex` and the DFE
values from the working tree, then lists every number in the paper that does not appear verbatim
in those sources. Against `d30bd82c` it reports four, all layout widths: `3.5` (`\tabcolsep`),
`0.95` (`\columnwidth` of Fig. 3 and the unknown-ISI table footnote), `1.05` (penalty-table
footnote width) and `0.325` (minipage width).

`python provenance_audit.py` passes on this branch and on main.

## Build

```bash
cd paper/ieee && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Needs the IEEEtran class (`texlive-publishers`). `refs.bib` is main's
`thesis/chapters/references.bib`, unchanged, followed by the entries added for this version
(the thesis itself, the repository, the DFE manuscript, Belfiore-Park, Qureshi, Rapp, Adam,
Widrow-Hoff).

## Open points for the authors

- Author list and affiliation line are a proposal; the supervisors have not approved co-authorship.
- No e-mail addresses are given.
- The DFE manuscript is cited as unpublished; replace it once it has a public version.
