# NLMS controller study

This is an isolated exploration with simulated uncoded BPSK hard forwarding. No thesis or article changes. Run in a fresh extracted copy under Linux, Python 3.12, GCC, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and Matplotlib. No dataset downloads. For analysis from saved counts run the last three commands only.

    bash run.sh
    python checks.py
    python confirm.py
    OPENBLAS_NUM_THREADS=1 python analyze.py
    python confirm_stats.py
    python report.py

To test saved weights instead of retraining, compile control.cpp using the command in run.sh and run python study.py test in place of bash run.sh. Floating point recursion can vary across architectures. Main observations are receiver decisions before adaptation. The clean and lookahead tests cover all five receivers. A NumPy implementation validates one complete fixed and neural block.

The simulated access channel uses a reduced NLOS Indoor Factory model, static independent TDL-D backhaul, 10 Msymbol/s and 20,000 symbols including 4096 pilots. The 120 by 60 and 300 by 150 metre halls are 10 metres high. Radial compression follows multipath. A=0 bypasses compression, 0.65 is strong and 1.2 is nominal. Hop two always uses A=1.2, its own noise, clean pilots and a fixed .05 payload step. No channel parameters are provided at test time. Both nodes use 17 complex observations with offsets -4 through 12 plus 12 prior signs, a .5 pilot step and NLMS denominator .01 plus input energy. Lookahead is matched in symbols. Computation budgets differ.

The controller scales only the payload update. Fixed uses multiplier 1. Margin uses min(1,2 abs(score)). VSS uses clip(8 times prior smoothed decision error power, .2, 1). The affine and 4-4-1 ReLU model use score magnitude, prior smoothed squared error, prior low-margin fraction and input energy. Both smoothers use 1/32. The 25-parameter network has frozen offline weights. It estimates the expected product of decision and true sign, clipped to [0,1]. The linear DFE continues adapting online. Training samples every 40th payload decision from plain DFE blocks at four steps. One training run reached the 60-epoch cap with a convergence warning. No guarantee of optimization or training-seed stability.

Training IDs 30000–30079, calibration IDs 31000–31059, nine nominal small-hall settings. Each method selected a global rate from six choices by total validation errors. All selected .05. The 14-condition screen uses 32000–32399, paired across methods and conditions. The follow-up uses 40000–40999 in one setting selected after the screen, without tuning. Each block scores 15904 bits. The bootstrap resamples paired trial IDs 10000 times in the screen and 20000 in the follow-up. Intervals are pointwise, conditional on training, with no multiplicity adjustment. Do not pool across conditions.

Arithmetic model per symbol includes 139 products, 138 additions, one division and one decision for plain NLMS. Zero steps save 47 products, 46 additions and one division. The optional smoothers cost four and five primitives per symbol. Controller overhead on payload is 4 (Margin or VSS), 11 (affine), or 47 (NN) including clipping. Excludes indexing, instrumentation, memory traffic, fixed initialization, offline training, propagation and destination computation. Equal primitive weights are illustrative. Denominator is correctly delivered bits including bits inside partially erroneous blocks.
