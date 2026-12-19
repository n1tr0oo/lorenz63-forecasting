"""Compare a fresh simulation to the published archive, excluding machine timings."""
from pathlib import Path
import csv, sys, json, math
import numpy as np
root = Path(__file__).resolve().parent
ref = root / "study/data"
run = Path(sys.argv[1]) / "study/data"
if ref.samefile(run):
    raise SystemExit("Use a newly trained data directory")
def rows(folder, name):
    with (folder / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def choices(folder):
    return json.loads((folder / "choices.json").read_text())["pick"]

failed = []
if choices(run) != choices(ref):
    failed.append("model selection")
print("Selected:", choices(run))
for name in sorted(p.name for p in ref.glob("*.csv") if p.name != "cost.csv"):
    a, b = rows(ref, name), rows(run, name)
    if not a or len(a)!=len(b) or list(a[0])!=list(b[0]):
        raise ValueError(name + " layout mismatch")
    mismatches = 0
    maximum = 0.
    for old, new in zip(a,b):
        for key, v in old.items():
            if key=="seconds" or v==new[key]:
                continue
            try:
                d = abs(float(v)-float(new[key]))
            except ValueError:
                mismatches += 1
                continue
            maximum = max(maximum,d)
            if not math.isfinite(d) or d>1e-7:
                mismatches += 1
    print(name, len(a), "rows, max absolute difference",maximum,"mismatches",mismatches)
    if mismatches:
        failed.append(name)
for row in rows(run,"contrasts.csv"):
    if row["noise"]=="5" and (row["interest"],row["reference"]) in [("N_fit","N_raw"),("B_fit","B_raw")]:
        print(row["interest"],row["delta"],row["lo"],row["hi"])
print("Fit over analog",rows(run,"analog.csv")[0]["fit_minus_analog"])
for path in sorted(ref.glob("*.npz")):
    with np.load(path, allow_pickle=False) as a, np.load(run/path.name, allow_pickle=False) as b:
        if set(a.files)!=set(b.files):
            raise ValueError(path.name+" key mismatch")
        bad = []
        for k in a.files:
            x,y = a[k],b[k]
            if x.shape!=y.shape or not np.allclose(x,y,rtol=0,atol=1e-7,equal_nan=True):
                bad.append(k)
        print(path.name, len(a.files), "arrays, mismatches", bad)
        if bad:
            failed.append(path.name)
if failed:
    raise SystemExit("Review differences: "+str(failed))
print("PASS")
