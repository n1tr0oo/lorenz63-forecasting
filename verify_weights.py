"""Compare tensors by key without deserializing arbitrary checkpoint objects."""
from pathlib import Path
import sys
import torch

reference = Path(__file__).resolve().parent / "study/data"
candidate = Path(sys.argv[1]) / "study/data"
if reference.samefile(candidate):
    raise SystemExit("Supply a new training run")
def weights(path):
    return torch.load(path, weights_only=True, map_location="cpu")

models = sorted(reference.glob("*.pt"))
if len(models) != 9:
    raise SystemExit("Incomplete archive")
for original in models:
    expected = weights(original)
    actual = weights(candidate / original.name)
    if expected.keys() != actual.keys():
        raise SystemExit("Parameter keys differ for "+original.name)
    for k in expected:
        torch.testing.assert_close(expected[k],actual[k],rtol=0,atol=0)
    print(original.name,len(expected),"parameter tensors match exactly")
