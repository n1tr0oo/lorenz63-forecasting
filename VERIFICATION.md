# Numerical verification · 19 December 2026

**Result: passed on the tested Windows CPU host.** This is a repeatability check by the project, not independent external replication.

A separate checkout and a new CPython 3.12.2 virtual environment were used on the original computer. The environment excluded system site packages. Dependencies came from the Python and PyTorch CPU package indexes, including cached wheels. See [the tested versions](windows-cpu.lock). No virtual machine or second operating system was tested.

## Runs

1. Archived replay checked 85 original SHA-256 entries, the historical lock records, 60 score rows, first-step identities, pairings and repeats. All six reference CSVs matched at absolute tolerance 1e-7.
2. The training runner copied only code and the study plan to a new directory with no observations, forecasts or weights. It generated Lorenz trajectories, trained six GRUs, selected settings on validation data and ran the primary test and three additional training/test pairs. The simulation and audit ended with exit code zero.
3. A separate comparison against archived results found zero differences for 11,085 rows in 12 CSVs after excluding seconds fields. All 276 arrays in 13 NPZ files passed. SHA-256 also matched for all 13 NPZ files, all nine PyTorch checkpoints and audit.json. All 54 GRU parameter tensors matched exactly.
4. Replaying the fresh outputs against the revised reference tables also passed, including the two plots generated from the new forecasts. The comparison checks numerical inputs to plots, not PDF byte identity.

| Paired gain at 5% noise | Archive (TU) | New run (TU) |
|---|---:|---:|
| Selected NVAR, fit vs raw | 1.331543 | 1.331543 |
| Stronger ridge, fit vs raw | 0.932129 | 0.932129 |
| Selected NVAR, fit vs post hoc analog | 0.186670 | 0.186670 |

The primary 95% bootstrap interval was [1.195310, 1.465776] TU. The audit using a different bootstrap sample gave [1.198729, 1.463966]. Across 512 origins, fitting prevented 233 early exits and introduced 14.

## Limits

CPU timings varied. Median batch time for fitted NVAR was 0.320 s in this run versus 0.215 s in the archive. Other work was running on the host. The timing benchmark and per-row seconds were excluded from numerical equality checks. Neither timestamps nor log files are expected to match. Repeating the computation cannot establish the original access chronology, recover unrecorded individual analog outcomes or prove generalization to other systems.

The original synthetic inputs and outputs are preserved in Git. New outputs are generated locally and are not committed again. For execution commands see [README](README.md).

[Matching hashes](fresh_matches.sha256) were computed on the newly generated artifacts and checked against the corresponding archived paths. All six regenerated CSVs also matched byte for byte on this host. The paths in this manifest refer to the archived counterparts.
