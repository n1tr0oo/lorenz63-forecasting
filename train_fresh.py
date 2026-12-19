"""Generate new data and train all models in a separate, initially empty tree."""
import os, sys, subprocess, shutil, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = "train check test analyse sensitivity replicate probes analog cost audit".split()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory, not an existing run")
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists():
        parser.error("Choose a new path. Existing runs are never overwritten.")
    dest.mkdir(parents=True)
    work = dest / "study"
    work.mkdir()
    for name in ["design.md", "core.py", *(s + ".py" for s in STEPS)]:
        shutil.copyfile(ROOT / "study" / name, work / name)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    for name in STEPS:
        print("Running", name, flush=True)
        subprocess.run([sys.executable, "-B", "-u", str(work / (name + ".py"))],
                       cwd=dest, env=env, check=True)
    print("Fresh run finished. Compare against the archive using compare_run.py.")

if __name__ == "__main__":
    main()
