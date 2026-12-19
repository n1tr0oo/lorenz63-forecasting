# Lorenz-63 forecasting from noisy observations

[Study design](study/design.md) · [Numerical checks](VERIFICATION.md)

At 5% observation noise, estimating the last two states from eight observations improved the mean capped horizon of the selected NVAR by 1.331543 time units relative to the raw pair. With a stronger ridge penalty the gain was 0.932129. Using a post hoc analog estimate from the same eight observations as the baseline reduced the gain to 0.186670 at the original penalty. These are paired results for this experiment. With clean inputs the fit shortened the horizon.

## 1. Reproduce tables and figures from archived forecasts

Use a normal Git clone or extract the complete source archive. No LFS, external data, API credentials or GPU are needed. Use 64-bit CPython 3.12.2. Run from the project root in a writable directory. On Windows PowerShell:

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -c windows-cpu.lock -r requirements.txt
.venv/Scripts/python.exe -I -B reproduce.py
~~~

On Linux use .venv/bin/python instead. Only package installation requires internet access. Do not disable Python assertions. The command checks the archived inputs and recomputes results in the ignored folder `regenerated/`. The two PDF plots are `survival.pdf` and `comparators.pdf`. See [REPLAY.md](REPLAY.md) for table mappings, tolerances and limitations.

## 2. Simulate and train from scratch

Install the CPU version of PyTorch in the same environment. The following commands use the Windows CPU build. The new destination must not exist. Use a new name for each run.

~~~powershell
.venv/Scripts/python.exe -m pip install -c windows-cpu.lock --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
.venv/Scripts/python.exe -I -B train_fresh.py fresh
.venv/Scripts/python.exe -I -B compare_run.py fresh
.venv/Scripts/python.exe -I -B verify_weights.py fresh
.venv/Scripts/python.exe -I -B reproduce.py --fresh fresh
~~~

Training copies only source files and the design document to a new folder. It generates development, validation and test trajectories, performs model selection, trains GRUs, evaluates forecasts, runs three fixed-setting replications and additional diagnostics, then audits the results. No stored predictions or model checkpoints are used to train. Output data are in `fresh/study/data/`. The comparison reads archived values only after training. The last command generates the revised tables and plots from new outputs in `fresh/regenerated/` and checks the supplied reference CSVs.

The comparison excludes runtime fields and the timing benchmark. Hardware, linear algebra libraries and PyTorch versions can affect chaotic rollouts. Inspect differences before interpreting them. A failed comparison never rewrites a reference value.

## Files and provenance

- `study/` contains the original scientific code and 85 archived study files including the code itself. Binary arrays and trained CPU weights are versioned directly. Preserve line endings for integrity checks. Never run historical scripts inside the archive.
- `inputs.sha256` records the original study hashes. The historical failed lock attempt and `test_original.py` are retained for audit only. Fresh training uses the corrected `test.py` and creates its own locks.
- `expected/` contains numerical reference outputs. The original primary analog control has aggregate results. Per-origin analog values in the revised comparison are reconstructed. Historical access times and missing original per-origin records cannot be established by rerunning the code.
- Source code and data were prepared separately from the broader literature review. No third-party credentials or local reviewer conversations are required.
