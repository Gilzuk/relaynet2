# RelayNet replication guide

Start at the extracted archive root. Verify the untouched files with sha256sum -c SHA256SUMS. Work in a second copy because simulations replace derived outputs. The main article is paper/ieee/main.pdf. Figure 7 is on page 12. The supplementary PDF uses the same bibliography and cross-references.

## Reproduce the industrial study offline

    cd supplementary/dfe_study/transfer200
    python -m pip install -r requirements-factory.txt
    bash reproduce.sh report

Use Linux x86-64 with Python 3.12. The report mode requires no compiler. It checks the selected positions, paired trial counts, receiver means, the deep fade and block passes. See FIELD.md for the measurement license, transformations, original checksums and commands for connecting external data. No raw measurement archive is bundled or downloaded automatically. The CA02 derivatives occupy about 2.3 MB.

| Experiment | Command from transfer200 | Trial output |
|---|---|---|
| Simulated Indoor Factory, first and independent second sets, both windows | bash reproduce.sh factory | factory_trials.csv, factory_358.csv, factory_46.csv |
| Robot route, both normalizations and both windows | bash reproduce.sh route | ca02_trials.csv, ca02_short_trials.csv |
| Both of the above | bash reproduce.sh all | Counts, tables, trajectory, standalone report |
| CPU timing on first slot | bash reproduce.sh timing | field_timing.csv |
| Optional raw CA02 import | bash reproduce.sh import /path/to/dichasus-ca02.tfrecords | ca02_subset.npz, ca02_track.npz |

Use GCC 14.2 for these simulations. Numerical results can depend on compiler flags and CPU. Timings are host dependent. The short and long tests reuse identical payloads within each setting. Each measured slot uses a static snapshot. The factory simulations are a reduced model.

## Experiment index for the rest of the paper

Paths below are relative to supplementary/dfe_study/transfer200. Follow each named guide for prerequisites, training and execution order. The industrial driver above covers only the factory extension. The earlier experiments use separate drivers.

| Experiment | Guide and entry points |
|---|---|
| Original thesis and secondary analysis | ../../../paper/ieee/README.md, secondary.py in that directory, ../make_review2_assets.py. Historical thesis data and software are referenced by commit. |
| Initial paired fits, memory, refitting and phase tracking | ../transfer/README.md and its protocol files. Start in ../transfer with study.py train and study.py test. |
| 200 paired training runs, shifts and SNR bounds | README.md sections Frozen transfer and Reference-channel bounds. Use verify.py and analyze.py on archived counts, then theory.py and compare_bounds.py. |
| Sensitivity, held-out profiles and gain | README.md section Sensitivity checks. Use sensitivity.py, ../transfer/heldout.py and gain.py. |
| Two nonlinear hops, MLSE and CSI mismatch | README.md sections Same DFE and Nonlinear MLSE. Run cascade.py before nonlinear_viterbi.py and partial_csi.py. |
| Drift, online adaptation, LTE/NR and six measured static CIRs | README.md sections Amplifier mismatch through Two-hop LTE. Start with stress.py, adapt.py and mobile.py. External CIR integration is in FIELD.md. |
| Width, urban channels, acquisition, teaching, QoS, coding | FOCUSED.md, sections Recover and Check or rerun. Restore experiments_pack.py archives before report generation. Follow the training order there for new simulations. |
| Fixed gateway, quantization, pilot recovery, CPU | FOCUSED.md section Deployment experiments. Use service.py, wider.py, asymmetric.py, recovery.py, timing.py and svc_report.py. |

Some earlier simulations require AVX-512 and GNU libmvec. Historical results quoted from the thesis require the referenced source revision for full retraining. Saved counts let readers inspect results without retraining. Original large measurement files stay with their publishers.

## Rebuild both papers

Use TeX Live with IEEEtran, IEEEoj, BibTeX and the fonts listed in paper/ieee/README.md. Keep the directory layout. From the archive root run

    cd paper/ieee
    pdflatex supplementary
    pdflatex main
    bibtex main
    bibtex supplementary
    for name in main supplementary main supplementary main; do pdflatex "$name"; done

Check both logs for undefined references. The plot is included. To regenerate it from the same positions and power values before compiling, run python robot_route.py in transfer200.
