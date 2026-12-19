# RelayNet selective NLMS comparison at matched QoS

Use Linux with Bash, g++, Python 3, NumPy, pandas and Matplotlib. Run from the extracted directory. No dataset downloads are needed.

## Reproduce the analysis and report from supplied trials

    export OPENBLAS_NUM_THREADS=1
    python pareto.py
    python plot.py

## Regenerate the held-out simulation

    bash go.sh

This compiles the detector, runs checks and replaces test.csv using six worker processes. Repeat the analysis commands above. The inputs are the supplied frozen weights, profiles and calibration data. This package does not retrain the network. To reconstruct picks.csv from calibration.csv alone, run python pareto.py freeze before analysis. Parent.md and Protocol.md describe earlier studies and accounting conventions. Use this README and pareto.py for this comparison.

## Interpretation

The reduced SISO indoor factory model is a simulation, with NLOS access and LOS backhaul. It omits the full spatial and antenna model. Each scenario uses 600 fresh paired blocks with seeds 55000 through 55599, reused across scenarios. Each block scores 15904 destination bits after 4096 pilots. The 35 scenario and target pairs share observations.

Choose the cheapest calibration setting within each family per scenario and target. This assumes the scenario is known at selection time. Require both mean destination BER at or below the limit and a minimum fraction of blocks at or below that limit. The five targets are illustrative. The test does not retune failed choices. In validation.csv, pass+ additionally meets separate one-sided 95% bounds on the mean (bootstrap) and fraction (Wilson). These are pointwise checks without simultaneous coverage.

matched_roll.csv uses rolling energy and matched_work.csv recomputes energy. The premium is 100 times the neural to classical cost ratio minus 100. Costs are equal-weight relay operation units per correct destination bit, excluding destination processing and memory traffic. They do not measure hardware latency or power. The front files report mean BER and cost independently of block-level constraints.
