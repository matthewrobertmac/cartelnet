"""E4 figures (200 dpi, light background) + CartelNet descriptive comparison on 2025-26 lots.

Usage: python figures.py <pulled_dir> <cartelnet_lot_max.parquet>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score  # noqa: E402

HERE = Path(__file__).resolve().parent
W, CN = Path(sys.argv[1]), Path(sys.argv[2])
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
sys.argv = [sys.argv[0], str(W), str(W)]
sys.path.insert(0, str(HERE))
from train import ap, summary  # noqa: E402

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
COL = {"settx": "#2a78d6", "lgbm_full": "#eb6834", "logreg_full": "#1baf7a", "lgbm_screens": "#eda100",
       "cartelnet_max": "#e87ba4"}
LAB = {"settx": "Set Transformer (bids + history + pair bias)", "lgbm_full": "LightGBM (screens + aggregated bidders)",
       "logreg_full": "Logistic regression (screens + aggregated bidders)", "lgbm_screens": "LightGBM (screens only)",
       "cartelnet_max": "max CartelNet firm score among bidders"}
D = pd.read_parquet(W / "scores_pub.parquet")
ev = json.load(open(W / "eval.json"))
te = D[D.split == "test"]


def pr_plot(ax, d, models, title):
    base = d.y.mean()
    for m in models:
        p, r, _ = precision_recall_curve(d.y, d[m])
        ax.plot(r, p, color=COL[m], lw=2, label=f"{LAB[m]}  (AP {ap(d.y.to_numpy(), d[m].to_numpy()):.3f})")
    ax.axhline(base, color="#888", ls="--", lw=1, label=f"base rate {base:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 0.65)
    ax.set_xlim(0, 1)
    ax.set_title(title, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right")


fig, ax = plt.subplots(figsize=(7.5, 5))
pr_plot(ax, te, ["settx", "lgbm_full", "logreg_full", "lgbm_screens"],
        f"Test lots 2022-23 (n={len(te):,}, {int(te.y.sum()):,} AMCU cartel lots)")
fig.tight_layout()
fig.savefig(FIG / "fig1_pr_curves_test.png", dpi=200)
plt.close(fig)

# lift by top-k% of lots
fig, ax = plt.subplots(figsize=(7.5, 4.5))
fr = np.logspace(-4, 0, 60)
for m in ["settx", "lgbm_full", "logreg_full", "lgbm_screens"]:
    o = np.argsort(-te[m].to_numpy(), kind="stable")
    ys = te.y.to_numpy()[o]
    cum = np.cumsum(ys)
    ks = np.maximum(1, (fr * len(ys)).astype(int))
    ax.plot(fr * 100, (cum[ks - 1] / ks) / ys.mean(), color=COL[m], lw=2, label=LAB[m])
ax.axhline(1, color="#888", ls="--", lw=1)
ax.set_xscale("log")
ax.set_xlabel("Top % of test lots flagged (log scale)")
ax.set_ylabel("Lift (precision / base rate)")
ax.set_title("Lift curve, test lots 2022-23", loc="left")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig3_lift_test.png", dpi=200)
plt.close(fig)

# attention heatmap for a top-ranked TEST lot that is a true positive (bidders anonymised A, B, C...)
att = json.load(open(W / "attention_top.json"))
tn, pn = att["tok_names"], att["pf_names"]
cands = [a for a in att["lots"] if a["y"] == 1 and 3 <= a["nb"] <= 8] or [a for a in att["lots"] if a["y"] == 1] \
    or att["lots"]
L = cands[0]
n = L["nb"]
names = [chr(65 + i) for i in range(n)]
A = np.array(L["attn_last"])
Pm = np.array(L["pairs"])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
im = axes[0].imshow(A, cmap="Blues", vmin=0)
for i in range(n):
    for j in range(n):
        if i == j:
            continue
        co = int(round(np.expm1(Pm[i, j, pn.index("co")])))
        idl = int(Pm[i, j, pn.index("id_any")])
        txt = f"{co}" + ("*" if idl else "")
        axes[0].text(j, i, txt, ha="center", va="center", fontsize=8,
                     color="white" if A[i, j] > A.max() * 0.6 else "#222")
axes[0].set_xticks(range(n), names)
axes[0].set_yticks(range(n), names)
axes[0].set_xlabel("attends to (key bidder)")
axes[0].set_ylabel("query bidder")
axes[0].grid(False)
axes[0].set_title("Last-layer attention (head mean)\ncell text: prior co-bids, * = identity link", loc="left",
                  fontsize=9)
fig.colorbar(im, ax=axes[0], fraction=0.046)
X = np.array(L["tokens_z"])
pw = np.array(L["pool_w"])
axes[1].barh(range(n), pw, color="#2a78d6", height=0.6)
axes[1].set_yticks(range(n), [f"{names[i]}  ({'won' if X[i, tn.index('won')] > 0 else 'lost'})" for i in range(n)])
axes[1].invert_yaxis()
axes[1].set_xlabel("attention-pooling weight")
axes[1].set_title(f"Pooling weights; lot score rank in test top-30,\nAMCU label = {L['y']}", loc="left", fontsize=9)
fig.suptitle("A top-ranked 2022-23 test lot (bidders anonymised; bids ordered by price rank)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(FIG / "fig2_attention_top_lot.png", dpi=200)
plt.close(fig)

# CartelNet descriptive comparison: 2025-01-01 .. 2026-09 lots, truncated follow-up
cn = pd.read_parquet(CN)
late = D[(D.split == "late") & (D.year >= 2025)].merge(cn, on="lot", how="left")
late["cartelnet_max"] = late.cn_max.fillna(late.cn_max.min() - 1)
cmp = {"n": int(len(late)), "positives": int(late.y.sum()), "base_rate": float(late.y.mean()),
       "share_lots_with_any_scored_bidder": float(late.cn_max.notna().mean()),
       "mean_share_bidders_scored": float(late.cn_cov.mean())}
for m in ["settx", "lgbm_full", "cartelnet_max"]:
    cmp[m] = summary(late.y.to_numpy(), late[m].to_numpy().astype(float))
# combination: rank-average of tender model and firm model
r = late[["settx", "cartelnet_max"]].rank(pct=True).mean(1)
cmp["rankavg_settx_cartelnet"] = summary(late.y.to_numpy(), r.to_numpy())
cmp["spearman_settx_cartelnet"] = float(late[["settx", "cartelnet_max"]].corr("spearman").iloc[0, 1])
json.dump(cmp, open(HERE / "cartelnet_comparison.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(7.5, 5))
pr_plot(ax, late, ["settx", "lgbm_full", "cartelnet_max"],
        f"Descriptive: lots 2025-01 to 2026-09 (n={len(late):,}; follow-up <= 21 months)")
fig.tight_layout()
fig.savefig(FIG / "fig4_cartelnet_2025_26.png", dpi=200)
plt.close(fig)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("pr_auc", "roc_auc", "p@100")})
                  for k, v in cmp.items()}, indent=1))
