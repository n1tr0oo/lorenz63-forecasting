# Lorenz-63 | Revision 03 | Replaying the archived analysis

Use a fresh checkout. From the folder containing this README and study/, use CPython 3.12.2 with the packages pinned in requirements.txt. If necessary prepare an isolated environment with python -m pip install -r requirements.txt before going offline. Keep Python assertions enabled. Then run

    python -I -B reproduce.py

No network access, graphics display, GPU, PyTorch installation or training is required for this command. Leave the supplied layout intact. The program verifies inputs.sha256 for all 85 archived study files and checks the plan, code and data locks. The original study scripts are included for inspection. Do not execute them in place. The original plan is study/design.md.

## What to expect

Outputs go to regenerated/. Repeating the command replaces its own outputs. The expected/ directory holds the reference results. See expected/scores.csv for model performance and expected/contrasts.csv for paired gains. Look for the integer-grid regression message, a successful check of archived results, gains near 1.331543, 0.932129 and 0.186670, and the CSV comparison message. Exit code zero indicates success. The plotted values come from regenerated results. Font rendering may differ by platform.

The interaction is the selected-map gain minus the stronger-penalty gain. Both interaction rows must yield 335 positive differences, 31 ties and 146 negative differences. The bootstrap seeds differ. The script derives signs from integer sample indices, using a common grid of thirds of a step to accommodate GRU averaging. The interaction_steps column contains whole sampling steps. A positive early_change counts an additional early exit. Positive values in that row indicate harm. Counts use exact comparison. The 1e-7 absolute tolerance for continuous CSV fields and 1e-10 numerical reconstruction checks are not thresholds for ties. Different linear algebra builds may affect the recovered map.

The original primary analog archive contained aggregates. Individual analog entries in paired.csv and the plotted distribution come from replaying this control with the recovered frozen map. Three repeat analog contrasts in banks.csv are copied from study/data/analog.csv with explicit flags. The original individual analog outcomes cannot be verified. The additional N_lin-N_raw row is a post hoc paired change in baseline. Timing, parameter, solver, permutation and window diagnostics are archived summaries. The command does not regenerate experiments, refit models or certify when the data were first accessed.


## What is recomputed

The offline command calculates capped first exits from archived forecasts against study/data/test.npz. Files b0.npz, b1.npz, b5.npz and b10.npz contain standardized inputs and non-GRU predictions by noise percentage. G41.npz through G43.npz contain seed-specific forecasts. The program uses saved fit and lin arrays, including the last two states for first-step analysis. It checks the recovered NVAR along the stored fitted rollout. Reconstruction of the primary analog predictions uses the clean library and the frozen update recovered from raw pairs and their recorded first predictions. It neither estimates fit and lin from noisy observations nor retrains the models. Independent validation of initialization would require reconstructing each estimator from the observations and clean bank, then comparing the resulting histories with the stored arrays. That check is separate from this command.

The opening comment in the preserved study/audit.py overstates its scope. This historical script checks hashes, saved forecast exits and aggregate contrasts, a separate primary bootstrap (20,000 draws, seed 144), early counts and raw input construction at 5%. It independently solves the selected NVAR regression by augmented least squares for first-step checks on saved raw, lin and fit pairs. It compares reference trajectories with DOP853 on every sixteenth origin. It neither fits those histories nor trains the GRU. It may write audit.json if absent. The replay does not invoke it.

## Finding secondary outcomes

All following paths are relative to study/data/. Files are original summaries. The replay writes separate results to regenerated/.

- metrics.csv has one row per noise percentage and method. vpt, lower, upper and median are in TU. vpt2 and vpt6 use thresholds 0.2 and 0.6. bad and no_exit are fractions. At steps 1, 10, 20, 40, 80, 160 and 240, nrmse_j is the root mean square of component errors divided componentwise by the clean training standard deviations before squaring. Pool over cases, coordinates and any GRU seeds. mse_j, rmse_j and mae_j use the coordinates after restoring their original scales. MSE is in squared units. At noise 5, nrmse_240 is 1.311507 for N_raw and 1.333345 for N_fit. The pointwise measure includes predictions after the first crossing.
- endpoints.csv uses the standardized last state at time zero. endpoint_rms pools squared errors across origins and coordinates before taking the root. mean_endpoint and median_endpoint summarize per-origin RMS. Both CSV files report elapsed time in seconds. Timing depends on hardware.
- curves.npz has 240 entries per vector. Index j−1 corresponds to 0.025 j TU. Keys follow p{noise}_{method}_nrmse and p{noise}_{method}_surv, for example p5_N_raw_surv. Survival counts origins without an exit through that step, averaging over seeds where applicable. At step 240 it gives the no-exit fraction. A first exit on step 240 also yields H = 6 TU but fails this survival test.
- raw denotes direct observations, lin affine reconstruction, fit eight-point learned-field fitting, short a two-point fit (pair2 input), end a fitted endpoint with raw lag and eq known-equation fitting. In regenerated/contrasts.csv the early_change row records 14 added early exits under wins, 265 unchanged under ties and 233 prevented under losses.
- choices.json contains the ordered validation scores. See study/train.py and S3. The targeted, unblinded study used an internal plan. File integrity cannot independently date first access.

