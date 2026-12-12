# Seminar figures (December 2026)

Figures for the department-seminar deck *RelayNet_Seminar_Composite_Distortions*
(kept in the private defense-notes repository). They redraw committed results (the
thesis pilot sweep and the post-thesis DFE study); no new simulation is run and no
thesis number changes.

| Command | Reads | Writes | Used on |
|---|---|---|---|
| `python supplementary/seminar/plot_seminar_pilot_sweep.py` | `e6_unknown_channel_results/e6_partial_ported_results.npy` (thesis Fig. 6.5(a)) | `seminar_pilot_sweep.png` | seminar v2, slide 8 |
| `python supplementary/seminar/plot_seminar_dfe_backup.py` | `supplementary/dfe_study/RelayNet_Composite_DFE_summary.csv` (post-thesis DFE study) | `seminar_dfe_backup.png` | seminar v2, hidden backup slide 11 |
| `python supplementary/seminar/seminar_constellation_data.py` | none (one seeded draw of the thesis hop-1 cascade) | `seminar_constellations.json` | seminar v7, slides 10 and 12 (native charts) |

The pilot-sweep figure shows 4 of the 6 tested pilot budgets (5, 10, 20, 200) on a
categorical axis, with the script's 95% intervals at every point and a 95% band
around the MLP reference. The script asserts the four values the slide quotes and
stops if the data disagree. Rerunning it gives a byte-identical PNG.

The DFE backup figure has the same series and values as defense-deck figure
`supplementary/dfe_study/deck_slide23_composite.png`, restyled for the seminar (background,
font, frame size, plain-number log axis, 95% bands on the no-pilot lines). It asserts the four
values the slide quotes and also reruns byte-identically.
