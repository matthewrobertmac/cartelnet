"""Labels for the joint variant: node ids and T+2y labels of the population at the train origins only."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(os.environ.get("CAPSTONE_ROOT", "/Users/taras/DeepLearning/cartel-capstone"))
here = Path(__file__).resolve().parent
nodes = pd.read_parquet(here / "data" / "nodes.parquet").set_index("edrpou").nid
out = {}
for T in ["2018-12-31", "2019-12-31", "2020-12-31"]:
    f = pd.read_parquet(ROOT / "data" / "features" / f"firm_{T}.parquet", columns=["edrpou", "seed_sanctioned", "y"])
    f = f[f.seed_sanctioned == 0]
    out[f"{T}__nid"] = nodes.reindex(f.edrpou).to_numpy().astype(np.int64)
    out[f"{T}__y"] = f.y.to_numpy().astype(np.float32)
np.savez(here / "data" / "sup_train.npz", **out)
print({k: v.shape for k, v in out.items()})
