"""E4 evaluation: val + test (once) metrics, buyer-clustered bootstrap CIs, paired deltas.

Usage: python evaluate.py <work_dir>
Writes <work_dir>/eval.json and <work_dir>/scores_pub.parquet (lot key, year, split, y, model scores; no firm ids).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.argv += [] if len(sys.argv) > 1 else ["work"]
W = Path(sys.argv[1])
sys.argv = [sys.argv[0], str(W), str(W)]
from train import ap, draws, summary  # noqa: E402

B_DRAWS = 1000
S = pd.read_parquet(W / "scores_settx.parquet")
Bl = pd.read_parquet(W / "scores_baselines.parquet")
assert (S.y.to_numpy() == Bl.y.to_numpy()).all()
models = ["settx", "settx_nobias", "settx_bidonly", "lgbm_full", "lgbm_screens", "logreg_full", "logreg_screens"]
D = pd.concat([Bl[["lot", "year", "split", "y", "buyer"]], S[["settx", "settx_nobias", "settx_bidonly"]],
               Bl[["lgbm_full", "lgbm_screens", "logreg_full", "logreg_screens"]]], axis=1)
D["y"] = D.y.astype(int)
out = {"models": models, "val": {}, "test": {}, "test_by_year": {}, "late_descriptive": {}}
for sp in ("val", "test"):
    d = D[D.split == sp]
    for m in models:
        out[sp][m] = summary(d.y.to_numpy(), d[m].to_numpy().astype(float))
    print(sp, {m: round(out[sp][m]["pr_auc"], 4) for m in models}, flush=True)
te = D[D.split == "test"].reset_index(drop=True)
y = te.y.to_numpy()
ds = draws(te.buyer.to_numpy(), B_DRAWS, seed=0)
boot = {m: {"ap": [], "roc": []} for m in models}
for k, i in enumerate(ds):
    yi = y[i]
    for m in models:
        s = te[m].to_numpy()[i]
        boot[m]["ap"].append(ap(yi, s))
        boot[m]["roc"].append(roc_auc_score(yi, s) if 0 < yi.sum() < len(yi) else np.nan)
    if k % 100 == 0:
        print("boot", k, flush=True)
for m in models:
    a, r = np.array(boot[m]["ap"]), np.array(boot[m]["roc"])
    out["test"][m]["pr_auc_ci"] = [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    out["test"][m]["roc_auc_ci"] = [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))]
out["paired_delta_pr_auc"] = {}
for ref in ("settx",):
    for m in models:
        if m == ref:
            continue
        dlt = np.array(boot[ref]["ap"]) - np.array(boot[m]["ap"])
        out["paired_delta_pr_auc"][f"{ref}-{m}"] = {
            "delta": out["test"][ref]["pr_auc"] - out["test"][m]["pr_auc"],
            "ci": [float(np.nanpercentile(dlt, 2.5)), float(np.nanpercentile(dlt, 97.5))],
            "p_one_sided": float(np.mean(dlt <= 0))}
dlt = np.array(boot["lgbm_full"]["ap"]) - np.array(boot["lgbm_screens"]["ap"])
out["paired_delta_pr_auc"]["lgbm_full-lgbm_screens"] = {
    "delta": out["test"]["lgbm_full"]["pr_auc"] - out["test"]["lgbm_screens"]["pr_auc"],
    "ci": [float(np.nanpercentile(dlt, 2.5)), float(np.nanpercentile(dlt, 97.5))], "p_one_sided": float(np.mean(dlt <= 0))}
out["n_buyer_clusters_test"] = int(te.buyer.nunique())
out["bootstrap_draws"] = B_DRAWS
for yr in (2022, 2023):
    d = te[te.year == yr]
    out["test_by_year"][str(yr)] = {m: summary(d.y.to_numpy(), d[m].to_numpy().astype(float)) for m in models}
for yr in (2024, 2025, 2026):
    d = D[D.year == yr]
    out["late_descriptive"][str(yr)] = {m: summary(d.y.to_numpy(), d[m].to_numpy().astype(float)) for m in models}
json.dump(out, open(W / "eval.json", "w"), indent=1)
D[D.split.isin(["val", "test", "late"])].drop(columns=["buyer"]).to_parquet(W / "scores_pub.parquet")
print("eval done", flush=True)
