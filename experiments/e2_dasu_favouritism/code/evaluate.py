"""E2 evaluation (test evaluated once): metrics with buyer-clustered bootstrap, P@k, secondary task, buyer-level risk,
violation-type mix among flagged tenders, attributions, figures, results.json.
Usage: python evaluate.py <feat_dir> <out_dir(scores, json)> <exp_dir>"""
import json
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/Users/taras/DeepLearning/cartel-capstone/src")
from capstone.metrics import ap, ci, draws, p_at, recall_at_frac  # noqa: E402

FEAT, OUT, EXP = sys.argv[1:4]
FIG = f"{EXP}/figures"
B = 500
COL = {"gnn": "#2a78d6", "lgbm": "#eb6834", "lr": "#1baf7a", "buyer_dasu_prior": "#eda100", "gnn_own": "#6250d6"}
NAME = {"gnn": "Hetero GNN (2-seed mean)", "lgbm": "LightGBM", "lr": "Logistic regression",
        "buyer_dasu_prior": "Buyer's prior DASU violations", "gnn_own": "GNN, tender-own features only"}
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "axes.axisbelow": True, "axes.labelcolor": "#0b0b0b", "savefig.dpi": 200})

Sb = pd.read_parquet(f"{OUT}/scores_baselines.parquet")
Sg = pd.read_parquet(f"{OUT}/scores_gnn.parquet")
T = pd.read_parquet(f"{FEAT}/tenders.parquet", columns=["tid", "b_c_viol", "b_c_viol_w", "b_c_mon", "log_val", "method"])
S = Sb.merge(Sg, on="tid", how="left").merge(T, on="tid", how="left")
S["buyer_dasu_prior"] = np.log1p(S.b_c_viol) + 0.5 * np.log1p(S.b_c_viol_w) + 1e-3 * np.log1p(S.b_c_mon)
te = S[S.split == "test"].reset_index(drop=True)
va = S[S.split == "val"].reset_index(drop=True)
y = te.y.values
models = ["gnn", "lgbm", "lr", "buyer_dasu_prior", "gnn_own"]
ds = draws(te.buyer_cl.values, B, seed=7)
KS = [100, 500, 1000, 5000]


def summ(yy, s):
    o = {"pr_auc": ap(yy, s), "roc_auc": float(roc_auc_score(yy, s))}
    for k in KS:
        o[f"p@{k}"] = p_at(yy, s, k)
    for f in (0.01, 0.05):
        o[f"recall@{int(f * 100)}%"] = recall_at_frac(yy, s, f)
    return o


res = {"test": {}, "val": {}, "paired_delta_pr_auc": {}, "monitored_subset": {}}
boot = {}
for m in models:
    s = te[m].values
    r = summ(y, s)
    bap = np.array([ap(y[i], s[i]) for i in ds])
    bauc = np.array([roc_auc_score(y[i], s[i]) for i in ds])
    bp = {k: np.array([p_at(y[i], s[i], k) for i in ds]) for k in [500, 1000]}
    boot[m] = bap
    r["pr_auc_ci"], r["roc_auc_ci"] = ci(bap), ci(bauc)
    for k in bp:
        r[f"p@{k}_ci"] = ci(bp[k])
    r["lift_pr_auc"] = r["pr_auc"] / y.mean()
    res["test"][m] = r
    res["val"][m] = {"pr_auc": ap(va.y.values, va[m].values), "roc_auc": float(roc_auc_score(va.y.values, va[m].values))}
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
for s_ in ["gnn_s1", "gnn_s2"]:
    res["test"][s_] = {"pr_auc": ap(y, te[s_].values), "roc_auc": float(roc_auc_score(y, te[s_].values))}
for a, b in [("gnn", "lgbm"), ("gnn", "lr"), ("lgbm", "lr"), ("gnn", "gnn_own"), ("lgbm", "buyer_dasu_prior")]:
    d = boot[a] - boot[b]
    res["paired_delta_pr_auc"][f"{a}-{b}"] = {"delta": res["test"][a]["pr_auc"] - res["test"][b]["pr_auc"], "ci": ci(d),
                                              "p_le_0": float((d <= 0).mean())}
res["test_counts"] = {"n": int(len(te)), "positives": int(y.sum()), "base_rate": float(y.mean()),
                      "n_buyers": int(te.buyer_cl.nunique()), "monitored": int(te.monitored.sum())}

# ---- secondary: violation given monitored
M = te[te.monitored == 1].reset_index(drop=True)
dsm = draws(M.buyer_cl.values, B, seed=8)
for m in ["gnn", "lgbm", "lr", "lgbm_mon", "buyer_dasu_prior"]:
    s = M[m].values
    bap = np.array([ap(M.y.values[i], s[i]) for i in dsm])
    res["monitored_subset"][m] = {"pr_auc": ap(M.y.values, s), "pr_auc_ci": ci(bap), "roc_auc": float(roc_auc_score(M.y.values, s))}
res["monitored_subset"]["n"], res["monitored_subset"]["base_rate"] = int(len(M)), float(M.y.mean())

# ---- buyer-level risk (aggregated; buyers with >= 10 test tenders), ranked by mean GNN score
bb = te.groupby("buyer_cl").agg(n=("y", "size"), viol=("y", "sum"), score=("gnn", "mean"), lg=("lgbm", "mean"))
bb = bb[bb.n >= 10].copy()
bb["decile"] = pd.qcut(bb.score.rank(method="first", ascending=False), 10, labels=False) + 1
dec = bb.groupby("decile").agg(buyers=("n", "size"), tenders=("n", "sum"), viol=("viol", "sum"))
dec["rate"] = dec.viol / dec.tenders
overall = bb.viol.sum() / bb.n.sum()
dec["lift"] = dec.rate / overall
res["buyer_level"] = {"n_buyers": int(len(bb)), "overall_rate": float(overall), "top_decile_lift": float(dec.lift.iloc[0]),
                      "top_decile_share_of_violations": float(dec.viol.iloc[0] / dec.viol.sum()),
                      "top_decile_share_of_tenders": float(dec.tenders.iloc[0] / dec.tenders.sum()),
                      "bottom_half_rate": float(dec.viol.iloc[5:].sum() / dec.tenders.iloc[5:].sum()),
                      "deciles": dec.reset_index().to_dict("records")}
# bootstrap the top-decile lift over buyers (rank fixed; resample buyers)
rng = np.random.default_rng(3)
lifts = []
bv = bb[["n", "viol", "decile"]].values
for _ in range(B):
    s = bv[rng.integers(0, len(bv), len(bv))]
    top = s[s[:, 2] == 1]
    lifts.append((top[:, 1].sum() / top[:, 0].sum()) / (s[:, 1].sum() / s[:, 0].sum()))
res["buyer_level"]["top_decile_lift_ci"] = ci(np.array(lifts))
bb_rank = bb.score.rank(ascending=False)
res["buyer_level"]["spearman_gnn_vs_lgbm_buyer_rank"] = float(bb.score.corr(bb.lg, method="spearman"))

# ---- violation-type mix: flagged (top 5% by GNN) positives vs all test positives
vt = pd.read_parquet(f"{FEAT}/viol_types.parquet")
k5 = int(round(0.05 * len(te)))
te["flag"] = 0
te.loc[np.argsort(-te.gnn.values, kind="stable")[:k5], "flag"] = 1
vt = vt.merge(te[["tid", "flag"]], on="tid")
vt["vtype"] = vt.vtype.fillna("").replace("", "unspecified")
ex = vt.assign(t=vt.vtype.str.split("|")).explode("t")[["tid", "t", "flag"]].drop_duplicates()
mix = ex.groupby(["t", "flag"]).tid.nunique().unstack(fill_value=0)
npos = te.groupby("flag").y.sum()
share = mix / npos
share.columns = ["not_flagged", "flagged_top5"]
share["all_positives"] = mix.sum(1) / npos.sum()
share = share.sort_values("all_positives", ascending=False)
res["violation_type_mix"] = {"flagged_positives": int(npos.get(1, 0)), "unflagged_positives": int(npos.get(0, 0)),
                             "precision_top5pct": float(te[te.flag == 1].y.mean()),
                             "share_of_tenders_with_type": share.head(12).round(4).to_dict("index")}

# ---- attributions
bj = json.load(open(f"{OUT}/baselines.json"))
gj = json.load(open(f"{OUT}/gnn.json"))
res["attributions"] = {"lgbm_mean_abs_shap_val_top15": dict(list(bj["lgbm_shap_val"].items())[:15]),
                       "gnn_val": gj["attributions_val"]}
res["tuning"] = {"gnn_best_cfg": gj["best_cfg"], "gnn_search": [{"cfg": s["cfg"], "val_ap": s["val_ap"], "minutes": s["minutes"]} for s in gj["search"]],
                 "gnn_final_seeds": [{k: f[k] for k in ["seed", "val_ap", "test_ap"]} for f in gj["final"]],
                 "gnn_own_val_ap": gj["ablation_own"]["val_ap"],
                 "lgbm_best": {k: bj["lgbm_best"][k] for k in ["learning_rate", "num_leaves", "min_child_samples", "feature_fraction", "lambda_l2"]},
                 "lr_search": bj["search"]["lr"], "lgbm_search": bj["search"]["lgbm"]}
json.dump(res, open(f"{EXP}/metrics_full.json", "w"), indent=1, default=float)

# ================================================================== figures
# F1 PR curves
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for m in ["gnn", "lgbm", "lr", "buyer_dasu_prior"]:
    p, r, _ = precision_recall_curve(y, te[m].values)
    lo, hi = res["test"][m]["pr_auc_ci"]
    ax.plot(r, p, color=COL[m], lw=2, label=f"{NAME[m]}  PR-AUC {res['test'][m]['pr_auc']:.3f} [{lo:.3f}, {hi:.3f}]")
ax.axhline(y.mean(), color="#8a8984", lw=1, ls="--", label=f"Base rate {y.mean():.3f}")
ax.set(xlabel="Recall", ylabel="Precision", title="Test 2023–2024: DASU-confirmed violations (tender level)", xlim=(0, 1), ylim=(0, 1))
ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/f1_pr_curves.png"); plt.close(fig)

# F2 precision@k with CIs
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ks = [500, 1000]
w = 0.2
for j, m in enumerate(["gnn", "lgbm", "lr", "buyer_dasu_prior"]):
    vals = [res["test"][m][f"p@{k}"] for k in ks]
    err = np.array([[vals[i] - res["test"][m][f"p@{k}_ci"][0], res["test"][m][f"p@{k}_ci"][1] - vals[i]] for i, k in enumerate(ks)]).T
    ax.bar(np.arange(len(ks)) + (j - 1.5) * w, vals, w * 0.92, color=COL[m], label=NAME[m], yerr=err, capsize=3,
           error_kw={"elinewidth": 1, "ecolor": "#52514e"})
ax.axhline(y.mean(), color="#8a8984", lw=1, ls="--", label="Base rate")
ax.set_xticks(range(len(ks)), [f"Top {k:,} tenders" for k in ks])
ax.set(ylabel="Precision (share with a confirmed violation)", title="Precision among the highest-scored test tenders (95% buyer-bootstrap CI)")
ax.title.set_fontsize(9.5)
ax.legend(fontsize=8, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/f2_precision_at_k.png"); plt.close(fig)

# F3 buyer deciles
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.bar(dec.index, dec.rate * 100, color=COL["gnn"], width=0.8)
ax.axhline(overall * 100, color="#8a8984", lw=1, ls="--", label=f"All buyers {overall * 100:.1f}%")
for d_, r_ in dec.rate.items():
    if d_ in (1, 10):
        ax.text(d_, r_ * 100 + 0.2, f"{r_ * 100:.1f}%", ha="center", fontsize=8, color="#0b0b0b")
ax.set_xticks(range(1, 11))
ax.set(xlabel="Buyer risk decile (1 = highest mean GNN score)", ylabel="Test tenders with a confirmed violation (%)",
       title=f"Buyer-level ranking: top decile lift {dec.lift.iloc[0]:.1f}× ({len(bb):,} buyers with ≥10 test tenders)")
ax.title.set_fontsize(9.5)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{FIG}/f3_buyer_deciles.png"); plt.close(fig)

# F4 violation-type mix
top = share.head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
yy = np.arange(len(top))
ax.barh(yy + 0.2, top.flagged_top5 * 100, 0.38, color=COL["gnn"], label=f"Flagged (top 5% by GNN), n={int(npos.get(1, 0)):,}")
ax.barh(yy - 0.2, top.not_flagged * 100, 0.38, color="#b9b8b2", label=f"Not flagged, n={int(npos.get(0, 0)):,}")
ax.set_yticks(yy, top.index)
ax.set(xlabel="Share of violation tenders citing the type (%)", title="Violation types among confirmed test violations")
ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(f"{FIG}/f4_violation_types.png"); plt.close(fig)

# F5 attributions
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
sh = pd.Series(bj["lgbm_shap_val"]).head(12).iloc[::-1]
axs[0].barh(sh.index, sh.values, color=COL["lgbm"])
axs[0].set(xlabel="Mean |SHAP| (log-odds), validation 2022", title="LightGBM: top features")
ga = gj["attributions_val"]
items = {**{f"feat: {k}": v for k, v in ga["feature_group_perm"].items()},
         **{f"edge: {k}": v for k, v in ga["relation_drop"].items() if not k.startswith("all_")},
         "edge: all history relations": ga["relation_drop"]["all_history(hist_s,hist_b,won_from,won_by)"]}
gs = pd.Series(items).sort_values()
axs[1].barh(gs.index, gs.values, color=[COL["gnn"] if i.startswith("feat") else "#6250d6" for i in gs.index])
axs[1].axvline(0, color="#52514e", lw=0.8)
axs[1].set(xlabel="Drop in val PR-AUC (permuted / removed)", title="GNN: feature groups and relations")
for a in axs:
    a.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/f5_attributions.png"); plt.close(fig)
print(json.dumps({k: res[k] for k in ["paired_delta_pr_auc", "buyer_level"]}, default=float)[:2000])
