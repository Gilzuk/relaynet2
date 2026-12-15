# IEEE journal version of the thesis

`main.tex` is a draft IEEEtran journal paper (two columns, 12 pages) condensed from the M.Sc. thesis
*Deep Learning Architectures for Two-Hop Relay Communication* (`thesis/`), with the post-thesis
decision-feedback-equalizer (DFE) study (`supplementary/dfe_study/`) added as a marked baseline.
`main.pdf` is the compiled draft.

## Where the numbers come from

- **Thesis results** are quoted from `thesis/chapters/*.tex` (Tables 2, 8, 34, 37, 38, 44, E6, the
  layer table, the MMSE, sequence-model, latency and memory tables, and the text). Nothing in
  `thesis/` or `results/` is modified; figures are included from `results/` directly.
- **DFE results** are not typed in: the paper `\input`s `supplementary/dfe_study/paper/paper_values.tex`,
  `values.tex` and the generated `tab_*.tex`, and includes its `fig_*.pdf`, all written by
  `supplementary/dfe_study/make_paper_assets.py` from committed data.
- The DFE study re-implemented and retrained every detector, the MLP included, so its numbers are
  comparable with one another but not with the thesis tables. The paper keeps them apart and marks
  them with a dagger.

`python paper/ieee/check_numbers.py` (run from the repository root) lists every number in the paper
that does not appear verbatim in those sources. At the time of writing it reports seven, each
accounted for: `0.92`, `0.95`, `0.26`, `0.27` are layout widths; `0.0002` (Hybrid vs. DF at 4 and
8 dB) and `0.20` (lower end of the QPSK AF/DF plateau, 0.2019 to 0.2447) are computed from
tabulated values; `120,000` (training windows per seed in the DFE study) is from the DFE
manuscript's methods and matches `RelayNet_DFE_simulation.py` (40,010 symbols at each of 5, 10 and 15 dB).

## Build

```bash
cd paper/ieee && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Needs the IEEEtran class (`texlive-publishers`). `refs.bib` is the thesis bibliography plus the
entries added for this version (DFE references, Rapp, Adam, Widrow-Hoff, the thesis itself, the
repository and the DFE manuscript).

## Open points for the authors

- Author list and affiliation line are a proposal; the supervisors have not approved co-authorship.
- No e-mail addresses are given.
- The DFE manuscript is cited as unpublished; replace it once it has a public version.
