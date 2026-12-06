"""Local post-hoc analysis + results.json assembly.

  * "unseen-cartel" subsets: drop positive lots whose AMCU decision (dec_id) already labelled a positive lot in an earlier
    split (train for val; train+val for test). This measures generalisation to NEW cartels rather than recognising
    cartels that were already active (and labelled) in training.
  * Buyer-clustered bootstrap (B=500) on those subsets.
Usage: python analysis_local.py <pulled_work_dir> <e4data_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W, E = Path(sys.argv[1]), Path(sys.argv[2])
sys.argv = [sys.argv[0], str(W), str(W)]
sys.path.insert(0, str(HERE))
from train import ap, draws, summary  # noqa: E402

D = pd.read_parquet(W / "scores_pub.parquet")
buyer = pd.read_parquet(E / "out" / "lots.parquet", columns=["lot", "buyer"])
seen = pd.read_parquet(E / "pos_seen.parquet")
D = D.merge(buyer, on="lot", how="left").merge(seen, on="lot", how="left")
D["seen_dec"] = D.seen_dec.fillna(0).astype(int)
models = ["settx", "settx_nobias", "lgbm_full", "logreg_full", "lgbm_screens"]
out = {}
for sp in ("val", "test"):
    d = D[(D.split == sp)]
    pos = d[d.y == 1]
    out[sp] = {"positives": int(len(pos)), "positives_seen_decision": int(pos.seen_dec.sum()),
               "share_seen": float(pos.seen_dec.mean())}
    u = d[~((d.y == 1) & (d.seen_dec == 1))].reset_index(drop=True)
    ds = draws(u.buyer.fillna("na").to_numpy(), 500, seed=1)
    res = {}
    for m in models:
        s = u[m].to_numpy().astype(float)
        y = u.y.to_numpy()
        b = np.array([ap(y[i], s[i]) for i in ds])
        r = summary(y, s)
        res[m] = {"pr_auc": r["pr_auc"], "pr_auc_ci": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
                  "roc_auc": r["roc_auc"], "p@100": r["p@100"], "p@250": r["p@250"], "base_rate": r["base_rate"],
                  "n": r["n"], "positives": r["positives"]}
        if m == "settx":
            bs = b
        else:
            dl = bs - b
            res[m]["delta_settx_minus_this"] = [float(res["settx"]["pr_auc"] - r["pr_auc"]),
                                                float(np.nanpercentile(dl, 2.5)), float(np.nanpercentile(dl, 97.5))]
    # seen-only positives: how well each model ranks lots of already-labelled cartels
    sn = d[~((d.y == 1) & (d.seen_dec == 0))]
    res_seen = {m: ap(sn.y.to_numpy(), sn[m].to_numpy().astype(float)) for m in models} if sn.y.sum() else {}
    out[sp]["unseen_cartel_subset"] = res
    out[sp]["seen_cartel_subset_pr_auc"] = res_seen
    print(sp, out[sp]["share_seen"], {m: round(v["pr_auc"], 4) for m, v in res.items()}, res_seen, flush=True)
json.dump(out, open(HERE / "unseen_cartel_analysis.json", "w"), indent=1)

# ---------- assemble results.json
ev = json.load(open(W / "eval.json"))
bv = json.load(open(W / "baselines_val.json"))
si = json.load(open(W / "settx_info.json"))
cn = json.load(open(HERE / "cartelnet_comparison.json"))
keep = ("n", "positives", "base_rate", "pr_auc", "pr_auc_ci", "roc_auc", "roc_auc_ci", "lift_pr_auc", "p@50", "p@100",
        "p@250", "p@500", "p@1000", "recall@1%", "recall@5%")
R = {
    "experiment": "E4 tender-level risk classifier (set Transformer over bids)",
    "label": ">=2 of the lot's bidders named in the same AMCU decision dated in (lot date, lot date + 3y]",
    "split": {"train": "2018-2020", "val": "2021", "test": "2022-2023", "descriptive": "2024-2026-09"},
    "selection": {"settx_best_cfg": si["best_cfg"], "settx_val": si["variants"], "baselines_val": bv},
    "test": {m: {k: v[k] for k in keep if k in v} for m, v in ev["test"].items()},
    "val": {m: {k: v[k] for k in keep if k in v} for m, v in ev["val"].items()},
    "paired_delta_pr_auc_test": ev["paired_delta_pr_auc"],
    "bootstrap": {"draws": ev["bootstrap_draws"], "cluster": "buyer", "n_buyer_clusters_test": ev["n_buyer_clusters_test"]},
    "test_by_year_pr_auc": {y: {m: v["pr_auc"] for m, v in d.items()} for y, d in ev["test_by_year"].items()},
    "late_descriptive_pr_auc": {y: {m: {"pr_auc": v["pr_auc"], "p@100": v["p@100"], "n": v["n"],
                                       "positives": v["positives"]} for m, v in d.items()}
                                for y, d in ev["late_descriptive"].items()},
    "unseen_cartel_analysis": out,
    "cartelnet_comparison_2025_26_descriptive": cn,
}
json.dump(R, open(HERE / "results.json", "w"), indent=1)
print("results.json written")
