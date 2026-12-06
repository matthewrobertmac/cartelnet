"""
Stage `evaluate`: validation and locked-test metrics, cluster-bootstrap CIs, paired comparisons,
subgroup error analysis, calibration, curves and the audit-budget view.

The test-score files are hashed into outputs/logs/test_lock.json before any test label is read.
Pre-specified comparisons are in PROTOCOL.md (written before the test origin was scored).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve

from .common import CFG, LOGS, SCO, SEED, TAB, TEST, VAL, log, sha256, update_metrics
from .data import population
from .labels import clusters
from .metrics import ap, boot_metric, brier, ci, holm, p_at, recall_at_frac, summary, tag, weights

LABELS = {
    "B0_activity_lr": "Activity-only LR", "B1_logreg": "Logistic regression", "B2_naive_bayes": "Naive Bayes",
    "B3_redflag": "Red-flag index", "B4_random_forest": "Random forest", "B5_lightgbm": "LightGBM",
    "B6_lightgbm_no_identity": "LightGBM (no identity)", "D1_mlp": "MLP", "D2_bidseq_transformer": "BidSeq Transformer",
    "D3_firm_gnn": "Firm GNN", "D4_cartelnet": "CartelNet", "A1_cartelnet_no_identity": "CartelNet (no identity)",
    "A2_cartelnet_no_graph": "CartelNet (no graph)", "E1_cartelnet_lgbm": "CartelNet + LightGBM ensemble"}
KIND = {k: ("Benchmark" if k.startswith("B") else "Deep learning" if k.startswith("D") else
            "Ablation" if k.startswith("A") else "Ensemble") for k in LABELS}
PRIMARY = ("D4_cartelnet", "B1_logreg")
SECONDARY = [("D4_cartelnet", "B5_lightgbm"), ("D4_cartelnet", "B0_activity_lr"), ("D1_mlp", "B1_logreg"),
             ("D2_bidseq_transformer", "B1_logreg"), ("D3_firm_gnn", "B1_logreg"), ("D3_firm_gnn", "D1_mlp"),
             ("D4_cartelnet", "D1_mlp"), ("D4_cartelnet", "A1_cartelnet_no_identity"),
             ("D4_cartelnet", "A2_cartelnet_no_graph"), ("E1_cartelnet_lgbm", "B5_lightgbm"),
             ("B5_lightgbm", "B1_logreg")]


AP = tag(lambda y, s: ap(y, s), "ap")


def PK(k):
    return tag(lambda y, s, k=k: p_at(y, s, k), f"p@{k}")


def scores(split: str, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for k in LABELS:
        f = SCO / f"{split}__{k}.parquet"
        if f.exists():
            s = pd.read_parquet(f).set_index("edrpou").score
            out[k] = s.reindex(frame.edrpou).to_numpy(float)
            assert not np.isnan(out[k]).any(), (split, k)
    return out


def rank(s):
    return pd.Series(s).rank(pct=True).to_numpy()


def ensemble(val_y, sv: dict, st: dict, a="D4_cartelnet", b="B5_lightgbm"):
    """Rank-average of the best deep model and the best tree model; weight chosen on validation."""
    if a not in sv or b not in sv:
        return None
    grid = np.linspace(0, 1, 11)
    aps = [ap(val_y, w * rank(sv[a]) + (1 - w) * rank(sv[b])) for w in grid]
    w = float(grid[int(np.argmax(aps))])
    sv["E1_cartelnet_lgbm"] = w * rank(sv[a]) + (1 - w) * rank(sv[b])
    st["E1_cartelnet_lgbm"] = w * rank(st[a]) + (1 - w) * rank(st[b])
    return {"weight_on_cartelnet": w, "val_ap_grid": dict(zip(map(float, grid), aps))}


def table(y, S: dict, ds, ks=(100, 250, 500)) -> pd.DataFrame:
    rows = []
    for k, s in S.items():
        m = summary(y, s)
        b_ap = boot_metric(y, s, ds, AP)
        row = {"model": k, "label": LABELS[k], "kind": KIND[k], **m, "pr_auc_lo": ci(b_ap)[0], "pr_auc_hi": ci(b_ap)[1]}
        for kk in ks:
            b = boot_metric(y, s, ds, PK(kk))
            row[f"p@{kk}_lo"], row[f"p@{kk}_hi"] = ci(b)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False)


def paired(y, S, ds, pairs) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        if a not in S or b not in S:
            continue
        for metric, fn in (("pr_auc", AP), ("p@250", PK(250))):
            da = boot_metric(y, S[a], ds, fn) - boot_metric(y, S[b], ds, fn)
            rows.append({"a": a, "b": b, "metric": metric, "delta": fn(y, S[a]) - fn(y, S[b]),
                         "lo": ci(da)[0], "hi": ci(da)[1], "p_one_sided": float(np.mean(da <= 0))})
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    m = df.metric == "pr_auc"
    df.loc[m, "p_holm"] = holm(df.loc[m, "p_one_sided"].to_numpy())
    return df


def subgroups(te: pd.DataFrame, S: dict, models: list[str]) -> pd.DataFrame:
    """AP within subgroups (negatives restricted to the same subgroup where the attribute is firm-level)."""
    rows = []
    q = pd.qcut(te.n_bids.rank(method="first"), 5, labels=["Q1 smallest", "Q2", "Q3", "Q4", "Q5 largest"])
    groups = {"Size quintile (n bids)": q.astype(str),
              "Identity link at T": np.where(te.n_identity_links > 0, "linked", "no link"),
              "Same-tender identical file at T": np.where(te.n_shared_file_same_tender > 0, "yes", "no"),
              "Firm type": np.where(te.is_sole_trader > 0, "sole trader", "company"),
              "Main procedure": np.select([te.share_price_quotation > 0.5, te.share_below_threshold > 0.5],
                                          ["price quotation", "below threshold"], "open/other")}
    for gname, g in groups.items():
        g = np.asarray(g)
        for lvl in sorted(set(g)):
            m = g == lvl
            y = te.y.to_numpy()[m]
            if y.sum() < 15:
                continue
            for k in models:
                s = S[k][m]
                rows.append({"group": gname, "level": lvl, "model": k, "n": int(m.sum()), "positives": int(y.sum()),
                             "base_rate": float(y.mean()), "pr_auc": ap(y, s), "lift": ap(y, s) / y.mean(),
                             "recall@5%": recall_at_frac(y, s, 0.05)})
    # positives-only attributes (office of the decision, case size): recall of each positive class at a 5% budget
    y = te.y.to_numpy()
    for gname, col in (("AMCU office", "office"), ("Case size", "case_bin")):
        vals = te[col].fillna("")
        for lvl in sorted(set(vals[y == 1])):
            m = (vals == lvl).to_numpy() & (y == 1)
            if m.sum() < 15:
                continue
            for k in models:
                thr = np.quantile(S[k], 0.95)
                rows.append({"group": gname, "level": lvl, "model": k, "n": int(m.sum()), "positives": int(m.sum()),
                             "base_rate": np.nan, "pr_auc": np.nan, "lift": np.nan,
                             "recall@5%": float((S[k][m] >= thr).mean())})
    return pd.DataFrame(rows)


def curves(y, S, models) -> dict[str, pd.DataFrame]:
    pr, roc, gains, pk = [], [], [], []
    n = len(y)
    for k in models:
        s = S[k]
        p, r, _ = precision_recall_curve(y, s)
        sel = np.unique(np.linspace(0, len(p) - 1, 400).astype(int))
        pr.append(pd.DataFrame({"model": k, "precision": p[sel], "recall": r[sel]}))
        f, t, _ = roc_curve(y, s)
        sel = np.unique(np.linspace(0, len(f) - 1, 400).astype(int))
        roc.append(pd.DataFrame({"model": k, "fpr": f[sel], "tpr": t[sel]}))
        o = np.argsort(-s, kind="stable")
        cy = np.cumsum(y[o])
        frac = np.unique(np.r_[np.linspace(0.001, 0.05, 50), np.linspace(0.05, 1, 96)])
        idx = np.maximum((frac * n).astype(int) - 1, 0)
        gains.append(pd.DataFrame({"model": k, "share_screened": frac, "recall": cy[idx] / y.sum()}))
        kk = np.r_[np.arange(10, 2001, 10)]
        pk.append(pd.DataFrame({"model": k, "k": kk, "precision": cy[kk - 1] / kk}))
    return {"pr": pd.concat(pr), "roc": pd.concat(roc), "gains": pd.concat(gains), "p_at_k": pd.concat(pk)}


def calibration(yv, yt, sv_dev, st_dev, models) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Platt scaling fitted on the validation origin (dev models), applied to the dev models' test scores."""
    rel, rows = [], []
    for k in models:
        if k not in sv_dev or k not in st_dev:
            continue
        lr = LogisticRegression(C=1e6).fit(sv_dev[k].reshape(-1, 1), yv)
        p = lr.predict_proba(st_dev[k].reshape(-1, 1))[:, 1]
        bins = pd.qcut(p, 10, duplicates="drop")
        d = pd.DataFrame({"p": p, "y": yt, "bin": bins}).groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index(drop=True)
        d["model"] = k
        rel.append(d)
        prior_p = p * yt.mean() / p.mean()           # prior-shift correction to the test base rate
        rows.append({"model": k, "brier": brier(yt, p), "brier_prior_shift": brier(yt, prior_p),
                     "brier_base_rate": brier(yt, np.full_like(p, yt.mean())), "mean_pred": float(p.mean()),
                     "base_rate": float(yt.mean()), "ece": float(np.sum(d.n * (d.pred - d.obs).abs()) / d.n.sum())})
    return pd.concat(rel), pd.DataFrame(rows)


def run() -> None:
    va, te = population(VAL), population(TEST)
    # ---- lock the test scores before reading test labels ----
    lock = {f.name: sha256(f) for f in sorted(SCO.glob("test*__*.parquet"))}
    (LOGS / "test_lock.json").write_text(json.dumps({"locked_files": lock}, indent=1))
    log(f"locked {len(lock)} test score files")

    yv, yt = va.y.to_numpy(), te.y.to_numpy()
    sv, st, std = scores("val", va), scores("test", te), scores("testdev", te)
    ens = ensemble(yv, sv, st)
    if ens:
        std["E1_cartelnet_lgbm"] = ens["weight_on_cartelnet"] * rank(std["D4_cartelnet"]) + \
            (1 - ens["weight_on_cartelnet"]) * rank(std["B5_lightgbm"])
    B = CFG["evaluation"]["bootstrap"]
    ds_v, ds_t = weights(clusters(va), B, SEED), weights(clusters(te), B, SEED + 1)
    log(f"val {len(va):,} firms, {int(yv.sum())} positives; test {len(te):,} firms, {int(yt.sum())} positives")

    tv = table(yv, sv, ds_v)
    tt = table(yt, st, ds_t)
    tv.to_csv(TAB / "val_metrics.csv", index=False)
    tt.to_csv(TAB / "test_metrics.csv", index=False)
    log("\n" + tt[["label", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "p@100", "p@250", "lift@250", "recall@5%"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    pt = paired(yt, st, ds_t, [PRIMARY] + SECONDARY)
    pt.to_csv(TAB / "test_paired.csv", index=False)
    pv = paired(yv, sv, ds_v, [PRIMARY] + SECONDARY)
    pv.to_csv(TAB / "val_paired.csv", index=False)
    log("\n" + pt.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    # refit vs dev models on test
    td = pd.DataFrame([{"model": k, "label": LABELS[k], "test_ap_dev_model": ap(yt, std[k]), "test_ap_refit": ap(yt, st[k])}
                       for k in st if k in std])
    td.to_csv(TAB / "test_dev_vs_refit.csv", index=False)

    # seed spread
    rows = []
    for k in LABELS:
        for split, y, frame in (("val", yv, va), ("test", yt, te)):
            for f in sorted(SCO.glob(f"{split}_s*__{k}.parquet")):
                s = pd.read_parquet(f).set_index("edrpou").score.reindex(frame.edrpou).to_numpy()
                rows.append({"model": k, "split": split, "seed": f.name.split("__")[0].split("_s")[1], "pr_auc": ap(y, s),
                             "p@250": p_at(y, s, 250)})
    pd.DataFrame(rows).to_csv(TAB / "seed_spread.csv", index=False)

    te2 = te.copy()
    te2["case_bin"] = np.where(te2.y == 1, np.where(te2.cases_size <= 2, "2-firm (or single) case", "3+ firm case"), "")
    main = [k for k in ["B0_activity_lr", "B1_logreg", "B5_lightgbm", "D1_mlp", "D2_bidseq_transformer", "D3_firm_gnn",
                        "D4_cartelnet", "A1_cartelnet_no_identity", "E1_cartelnet_lgbm"] if k in st]
    subgroups(te2, st, main).to_csv(TAB / "test_subgroups.csv", index=False)
    for name, df in curves(yt, st, list(st)).items():
        df.to_csv(TAB / f"test_curve_{name}.csv", index=False)
    rel, cal = calibration(yv, yt, sv, std, main)
    rel.to_csv(TAB / "calibration_bins.csv", index=False)
    cal.to_csv(TAB / "calibration.csv", index=False)

    # audit budget: how many sanctioned firms an inspector finds per budget
    rows = []
    for k in main + ["B3_redflag"]:
        for f in CFG["evaluation"]["audit_budgets"]:
            n = int(round(f * len(yt)))
            hits = int(yt[np.argsort(-st[k], kind="stable")[:n]].sum())
            rows.append({"model": k, "budget_share": f, "audits": n, "hits": hits, "precision": hits / n,
                         "random_hits": n * yt.mean(), "recall": hits / yt.sum()})
    pd.DataFrame(rows).to_csv(TAB / "audit_budget.csv", index=False)

    # scores of test firms for the error analysis / web app (anonymised index, no firm codes)
    keep = pd.DataFrame({"y": yt, **{k: rank(st[k]) for k in main}})
    for c in ["n_bids", "n_identity_links", "n_shared_file_same_tender", "win_rate", "share_close_loser", "is_sole_trader",
              "firm_region", "main_cpv2", "cobid_degree", "office", "cases_size"]:
        keep[c] = te[c].to_numpy()
    keep.to_parquet(TAB / "test_firm_ranks.parquet", index=False)

    update_metrics("evaluation", {
        "val": tv.set_index("model").to_dict("index"), "test": tt.set_index("model").to_dict("index"),
        "paired_test": pt.to_dict("records"), "paired_val": pv.to_dict("records"), "ensemble": ens,
        "test_lock": "outputs/logs/test_lock.json"})
