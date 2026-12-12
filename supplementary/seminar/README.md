# Seminar figures (December 2026)

Figures for the department-seminar deck *RelayNet_Seminar_Composite_Distortions*
(kept in the private defense-notes repository). They redraw thesis results; no
new simulation is run and no thesis number changes.

| Command | Reads | Writes | Used on |
|---|---|---|---|
| `python supplementary/seminar/plot_seminar_pilot_sweep.py` | `e6_unknown_channel_results/e6_partial_ported_results.npy` (thesis Fig. 6.5(a)) | `seminar_pilot_sweep.png` | seminar v2, slide 8 |

The pilot-sweep figure shows 4 of the 6 tested pilot budgets (5, 10, 20, 200) on a
categorical axis, with the script's 95% intervals at every point and a 95% band
around the MLP reference. The script asserts the four values the slide quotes and
stops if the data disagree. Rerunning it gives a byte-identical PNG.
