"""Stage `export`: aggregated, identifier-free data for the web app (webapp/data.json)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import LOGS, ROOT, TAB, read_metrics, read_part

MAIN = ["D4_cartelnet", "E1_cartelnet_lgbm", "D3_firm_gnn", "D1_mlp", "D2_bidseq_transformer", "B5_lightgbm",
        "B1_logreg", "B0_activity_lr"]


def recs(df: pd.DataFrame, nd: int = 5) -> list[dict]:
    return json.loads(df.round(nd).to_json(orient="records"))


def run() -> None:
    m = read_metrics()
    out: dict = {}
    out["populations"] = recs(pd.read_csv(TAB / "eda_populations.csv"))
    out["build"] = m.get("build_tables", {})
    out["test"] = recs(pd.read_csv(TAB / "test_metrics.csv"))
    out["val"] = recs(pd.read_csv(TAB / "val_metrics.csv"))
    out["paired"] = recs(pd.read_csv(TAB / "test_paired.csv"))
    # exact cumulative hits for the audit-budget simulator (top 15% of firms)
    r = pd.read_parquet(TAB / "test_firm_ranks.parquet")
    n = len(r)
    kmax = int(0.15 * n)
    ks = np.unique(np.r_[np.arange(1, 200), np.linspace(200, kmax, 400).astype(int)])
    cum = {}
    for mname in [c for c in MAIN if c in r]:
        o = np.argsort(-r[mname].to_numpy(), kind="stable")
        cy = np.cumsum(r.y.to_numpy()[o])
        cum[mname] = cy[ks - 1].astype(int).tolist()
    out["budget"] = {"n": int(n), "positives": int(r.y.sum()), "k": ks.tolist(), "hits": cum}
    for c in ("pr", "roc", "gains"):
        d = pd.read_csv(TAB / f"test_curve_{c}.csv")
        d = d[d.model.isin(MAIN)]
        out[f"curve_{c}"] = {k: recs(g.drop(columns="model").iloc[::2], 4) for k, g in d.groupby("model")}
    out["subgroups"] = recs(pd.read_csv(TAB / "test_subgroups.csv"))
    for name in ("calibration_bins", "calibration", "seed_spread", "audit_budget", "test_dev_vs_refit"):
        f = TAB / f"{name}.csv"
        if f.exists():
            out[name] = recs(pd.read_csv(f))
    out["tuning"] = {a: recs(pd.read_csv(TAB / f"tuning_{a}.csv")) for a in ("mlp", "seq", "gnn", "cartelnet")
                     if (TAB / f"tuning_{a}.csv").exists()}
    out["tuning_best"] = read_part("tuning")
    out["final"] = read_part("final")
    hist = {}
    for k in ("D1_mlp", "D2_bidseq_transformer", "D3_firm_gnn", "D4_cartelnet"):
        f = LOGS / f"final_hist_{k}.json"
        if f.exists():
            hist[k] = json.loads(f.read_text())[0]
    out["histories"] = hist
    for name in ("shap_lightgbm", "ig_cartelnet", "lr_coefficients", "attention_by_token"):
        f = TAB / f"{name}.csv"
        if f.exists():
            d = pd.read_csv(f)
            if name == "attention_by_token":
                d = d.groupby("token_type").attn_ratio.median().reset_index()
            out[name] = recs(d.head(25) if name != "attention_by_token" else d)
    f = TAB / "perm_importance_D4_cartelnet.csv"
    if f.exists():
        out["perm_cartelnet"] = recs(pd.read_csv(f))
    f = TAB / "tsne_cartelnet.csv"
    if f.exists():
        t = pd.read_csv(f)
        t = pd.concat([t[t.label == 1], t[t.label == 0].sample(min(2500, (t.label == 0).sum()), random_state=0)])
        out["tsne"] = recs(t[["x", "y_", "label", "logit"]], 3)
    # EDA
    v = pd.read_csv(TAB / "eda_volume.csv")
    out["eda_volume"] = recs(v.groupby("year").agg(bids=("bids", "sum"), lots=("lots", "sum")).reset_index())
    d = pd.read_csv(TAB / "eda_decisions_by_year_office.csv")
    out["eda_decisions"] = recs(d.groupby("year").agg(firms=("firms", "sum"), decisions=("decisions", "sum")).reset_index())
    out["eda_offices"] = recs(d.groupby("office").agg(firms=("firms", "sum")).reset_index().sort_values("firms", ascending=False))
    out["eda_timing"] = recs(pd.read_csv(TAB / "eda_timing_artefact.csv"))
    out["eda_identity"] = recs(pd.read_csv(TAB / "eda_identity_by_label.csv"))
    out["eda_case_sizes"] = recs(pd.read_csv(TAB / "eda_case_sizes.csv"))
    prof = pd.read_csv(TAB / "eda_feature_profile.csv")
    out["eda_univariate"] = recs(prof[["feature", "family", "univariate_auc", "missing"]])
    out["ensemble"] = m.get("evaluation", {}).get("ensemble")
    f = ROOT / "experiments" / "summary.json"
    if f.exists():
        out["extensions"] = json.loads(f.read_text())
    p = ROOT / "webapp" / "data.json"
    from .explorer import clean
    p.write_text(json.dumps(clean(json.loads(json.dumps(out, default=str))), separators=(",", ":"), allow_nan=False))
    print(f"wrote {p} ({p.stat().st_size / 1e3:.0f} kB)")
