"""Print the final-refit variants for an arch: the BCE control plus the nnPU / uPU c with the best mean
validation AP (dev logs only; no test labels are read)."""
import json, sys
from pathlib import Path
import numpy as np
arch = sys.argv[1]
best = {}
for f in sorted((Path(__file__).parent / "logs").glob(f"dev__{arch}__*.json")):
    d = json.loads(f.read_text()); v = d["variant"]; m = float(np.mean([r["val_ap"] for r in d["seeds"]]))
    print(f"{v:12s} {m:.4f}", file=sys.stderr)
    k = v.split(":")[0]
    if k in ("nnpu", "upu", "nnpuw") and m > best.get(k, ("", -1))[1]:
        best[k] = (v, m)
print(" ".join(["bce"] + [best[k][0] for k in ("nnpu", "upu", "nnpuw") if k in best]))
