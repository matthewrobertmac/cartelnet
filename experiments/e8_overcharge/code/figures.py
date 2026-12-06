"""E8 figures (200 dpi, light background). Usage: figures.py <work_dir with analysis.json, *_anon.parquet, train_report_all.json> <figdir>"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

work, figdir = sys.argv[1:3]
R = json.load(open(f"{work}/analysis.json"))
TR = json.load(open(f"{work}/train_report_all.json"))
O = pd.read_parquet(f"{work}/oos_anon.parquet")
H = pd.read_parquet(f"{work}/hold2024_anon.parquet")
COL = {"D4_cartelnet": "#2a78d6", "B5_lightgbm": "#eb6834", "B1_logreg": "#1baf7a"}
NAME = {"D4_cartelnet": "CartelNet (D4)", "B5_lightgbm": "LightGBM (B5)", "B1_logreg": "Logistic regression (B1)"}
GRAY, INK, INK2 = "#8a8985", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.8, "figure.facecolor": "white"})
scorers = [s for s in COL if s in R["scorers"]]
pct = lambda v: 100 * np.expm1(np.asarray(v))

# ---------- F1: dose-response ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, c, ttl in zip(axes, ["mlp_nocomp", "mlp_comp"], ["Fair price without competition control",
                                                          "Fair price holding number of bidders fixed"]):
    for k, s in enumerate(scorers):
        rows = [r for r in R["deciles"][f"{s}|{c}"] if r["spec"] == "both"]
        xs, m, lo, hi = [], [], [], []
        for r in rows:
            x = {"0": -0.6, "top1%": 11.6}.get(r["group"], None)
            x = float(r["group"]) if x is None else x
            xs.append(x + (k - 1) * 0.18); m.append(r["mean"]); lo.append(r["lo"]); hi.append(r["hi"])
        m, lo, hi = pct(m), pct(lo), pct(hi)
        xs = np.array(xs)
        ax.errorbar(xs, m, yerr=[m - lo, hi - m], fmt="o", ms=4.5, color=COL[s], lw=1.2, capsize=0,
                    label=NAME[s] if ax is axes[0] else None)
        ax.plot(xs[1:11], m[1:11], color=COL[s], lw=1.2, alpha=0.6)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks([-0.6] + list(range(1, 11)) + [11.6])
    ax.set_xticklabels(["not\nscored"] + [str(i) for i in range(1, 11)] + ["top\n1%"])
    ax.set_xlabel("Winner's risk decile at the 2024-12-31 origin (10 = highest)")
    ax.set_title(ttl, fontsize=10, color=INK, loc="left")
axes[0].set_ylabel("Price premium vs fair model, %\n(buyer + cell fixed effects)")
axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("Do riskier winners charge more? Out-of-sample premium by risk decile, lots awarded 2025–2026",
             x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout()
fig.savefig(f"{figdir}/fig1_dose_response.png", dpi=200)
plt.close(fig)

# ---------- F2: premium distribution by group ----------
s = "D4_cartelnet"
p = O[f"pct_{s}"].fillna(0).values
grp = np.where(p > 0.99, "Top 1%", np.where(p > 0.95, "Top 1–5%", "All other winners"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
bins = np.linspace(-1.2, 0.8, 81)
cols = {"All other winners": GRAY, "Top 1–5%": "#eb6834", "Top 1%": "#2a78d6"}
for ax, c, ttl in zip(axes, ["prem_mlp_nocomp", "prem_mlp_comp"], ["Premium, no competition control",
                                                                    "Premium, bidders held fixed"]):
    for g in ["All other winners", "Top 1–5%", "Top 1%"]:
        v = O[c].values[grp == g]
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=cols[g],
                label=f"{g} (n={len(v):,}, median {np.median(v):+.3f})")
    ax.set_xlabel("log premium (actual − predicted log price ratio)")
    ax.set_xlim(-0.8, 0.6); ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.set_title(ttl, fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
axes[0].set_ylabel("density")
fig.suptitle("Premium distribution by CartelNet risk group, lots awarded 2025–2026 (raw, before fixed effects)",
             x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout()
fig.savefig(f"{figdir}/fig2_premium_distribution.png", dpi=200)
plt.close(fig)

# ---------- F3: fair-price model diagnostics ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
ax = axes[0]
for c, col, lab in [("mlp_nocomp", "#2a78d6", "MLP, no competition"), ("mlp_comp", "#eb6834", "MLP, with bidders")]:
    m = TR["models"][c]
    e = np.arange(1, len(m["curve_val_mse"]) + 1)
    ax.plot(e, m["curve_train_mse"], color=col, lw=2, ls="--")
    ax.plot(e, m["curve_val_mse"], color=col, lw=2, label=f"{lab} (best ep {m['best_epoch']})")
ax.set_xlabel("epoch (dev fit 2016–2023)"); ax.set_ylabel("MSE (solid: 2024 holdout, dashed: train)")
ax.legend(frameon=False, fontsize=8); ax.set_title("Learning curves", fontsize=10, loc="left", color=INK)
ax = axes[1]
hb = ax.hexbin(H.hold_mlp_comp, H.y, gridsize=60, bins="log", cmap="Blues", extent=(-1.0, 0.3, -2.0, 0.6), mincnt=1)
ax.plot([-1, 0.3], [-1, 0.3], color=INK2, lw=1)
ax.set_xlabel("predicted log(win / estimate)"); ax.set_ylabel("actual")
ax.set_title("2024 holdout, MLP with bidders", fontsize=10, loc="left", color=INK)
ax = axes[2]
names = ["mlp_nocomp", "lgb_nocomp", "mlp_comp", "lgb_comp"]
lab = ["MLP\nno comp.", "LightGBM\nno comp.", "MLP\nbidders", "LightGBM\nbidders"]
r2h = [R["fair_diag"][n]["hold2024_r2"] for n in names]
r2o = [R["fair_diag"][n]["oos_r2"] for n in names]
x = np.arange(4)
ax.bar(x - 0.2, r2h, 0.38, color="#2a78d6", label="2024 holdout (dev model)")
ax.bar(x + 0.2, r2o, 0.38, color="#eb6834", label="2025–26 out of sample (refit)")
for i in range(4):
    ax.text(x[i] - 0.2, r2h[i] + 0.005, f"{r2h[i]:.3f}", ha="center", fontsize=7.5, color=INK2)
    ax.text(x[i] + 0.2, r2o[i] + 0.005, f"{r2o[i]:.3f}", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("R²")
ax.set_ylim(0, 0.52); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title("Fit quality", fontsize=10, loc="left", color=INK)
fig.suptitle("Fair-price models of log(winning bid / estimate)", x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout()
fig.savefig(f"{figdir}/fig3_fair_model_diagnostics.png", dpi=200)
plt.close(fig)

# ---------- F4: estimates across specifications ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
specs = ["raw", "cell", "buyer", "both"]
slab = {"raw": "raw difference", "cell": "CPV×region×proc.×size", "buyer": "buyer FE", "both": "buyer + cell FE"}
for ax, g in zip(axes, ["top1", "top5"]):
    yt, yl = [], []
    yy = 0
    for c in ["mlp_nocomp", "mlp_comp"]:
        for sp in specs:
            for k, s in enumerate(scorers):
                r = R["estimates"][f"{s}|{g}|premium_{c}|{sp}"]
                y0 = yy + (k - 1) * 0.22
                ax.errorbar(pct(r["beta"]), y0, xerr=[[pct(r["beta"]) - pct(r["lo"])], [pct(r["hi"]) - pct(r["beta"])]],
                            fmt="o", ms=4.5, color=COL[s], lw=1.2, label=NAME[s] if (yy == 0 and ax is axes[0]) else None)
            yt.append(yy); yl.append(f"{slab[sp]}\n({'no comp.' if c == 'mlp_nocomp' else 'bidders fixed'})")
            yy += 1
        yy += 0.6
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5); ax.invert_yaxis()
    ax.set_title("Top 1% of firms" if g == "top1" else "Top 5% of firms", fontsize=10, loc="left", color=INK)
fig.supxlabel("premium of flagged winners vs all other winners, % (95% CI, bootstrap clustered by buyer)", fontsize=9.5, color=INK2)
fig.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
fig.suptitle("Premium by specification, MLP fair price, 2025–26 lots", x=0.01, ha="left",
             fontsize=11.5, color=INK)
fig.tight_layout()
fig.savefig(f"{figdir}/fig4_estimates_by_spec.png", dpi=200)
plt.close(fig)
print("figures done")
