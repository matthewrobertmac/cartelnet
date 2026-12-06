"""E3 figures (light background, 200 dpi) from the VM outputs pulled into results_vm/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

HERE = Path(__file__).resolve().parent
R = HERE / "results_vm"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = {"tgn": "#1f77b4", "tgn_tab": "#2ca02c", "tab": "#9467bd", "D4_cartelnet": "#d62728", "D1_mlp": "#7f7f7f"}
NAME = {"tgn": "TGN (stream only)", "tgn_tab": "TGN + static features", "tab": "Static features, same head",
        "D4_cartelnet": "CartelNet (D4)", "D1_mlp": "MLP (D1)"}
best = json.load(open(HERE / "results.json"))["selected_tgn_config"]

# ---- F1 training curves ---------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for i, tag in enumerate(sorted(p.name for p in R.glob("runs/*"))):
    rows = [json.loads(l) for l in open(R / "runs" / tag / "train_log.jsonl")]
    st = [r for r in rows if "step" in r]
    ep = [r for r in rows if "val_link_ap_2022" in r]
    sel = R / f"select_{tag}.json"
    lab = tag.split("_")[0]
    col = plt.cm.tab10(i)
    # cumulative step index across epochs
    steps, cum, prev = [], 0, 0
    per_ep = {}
    for r in st:
        per_ep.setdefault(r["epoch"], []).append(r)
    xs, ys = [], []
    for e in sorted(per_ep):
        n = max(r["step"] for r in per_ep[e])
        for r in per_ep[e]:
            xs.append(e - 1 + r["step"] / n)
            ys.append(r["loss"])
    ax[0].plot(xs, ys, color=col, lw=1.2, label=lab)
    ax[1].plot([r["epoch"] for r in ep], [r["val_link_ap_2022"] for r in ep], "o-", color=col, label=lab)
    if sel.exists():
        s = json.load(open(sel))
        ax[2].plot(range(1, len(s) + 1), [r["val_ap_mean"] for r in s], "o-", color=col, label=lab)
ax[0].set(title="Link-prediction loss (running mean within epoch, train ≤2021)", xlabel="epoch", ylabel="BCE (pos+neg)")
ax[1].set(title="Held-out 2022 link prediction", xlabel="epoch", ylabel="average precision")
ax[2].set(title="Firm head on snapshot: validation 2022", xlabel="TGN epoch", ylabel="PR-AUC (3 seeds)")
ax[2].axhline(0.0587, color=C["D4_cartelnet"], ls="--", lw=1)
ax[2].text(1, 0.0592, "CartelNet val", color=C["D4_cartelnet"], fontsize=8)
ax[2].axhline(0.0408, color="grey", ls=":", lw=1)
ax[2].text(1, 0.0413, "activity-only LR val", color="grey", fontsize=8)
for a in ax:
    a.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "f1_training_curves.png", dpi=200)

# ---- F2 PR curves on test ------------------------------------------------------------------------------
t = pd.read_parquet(R / "head" / "test_scores_noid.parquet")
res = json.load(open(R / "head" / "head_results.json"))
fig, ax = plt.subplots(figsize=(6.2, 4.6))
for k in ["D4_cartelnet", "D1_mlp", "tgn_tab", "tgn"]:
    if k not in t:
        continue
    p, r, _ = precision_recall_curve(t.y, t[k])
    m = res["test"][k]
    ax.plot(r, p, color=C[k], lw=1.6, label=f"{NAME[k]}  PR-AUC {m['pr_auc']:.3f} "
                                            f"[{m['pr_auc_ci'][0]:.3f}, {m['pr_auc_ci'][1]:.3f}]")
ax.axhline(t.y.mean(), color="black", lw=0.8, ls=":", label=f"base rate {t.y.mean():.3f}")
ax.set(xlabel="recall", ylabel="precision", ylim=(0, 0.5), title="Test origin 2024-12-31 (labels to 2026-09-21)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "f2_pr_curve_test.png", dpi=200)

# ---- F3 memory trajectories + attention by event type (validation origin firms) ------------------------
tr = np.load(R / "traj.npz")
y_tr = np.load(R / "track_labels.npy")      # 1 = sanctioned in (2022-12-31, 2024-12-31], 0 = random others
months = pd.to_datetime(tr["month"])
mem = tr["mem"].astype(np.float32)            # (months, n_track, M)
norm = np.linalg.norm(mem, axis=2)
emb = tr["emb"].astype(np.float32)
# direction separating the groups at the training origins only (2018-2020): projection trajectory
tmask = np.isin(tr["month"], ["2018-12-31", "2019-12-31", "2020-12-31"])
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for g, col, lab in ((1, C["D4_cartelnet"], "sanctioned 2023-24"), (0, C["tgn"], "random other firms")):
    m = y_tr == g
    active = norm[:, m] > 0
    drift = np.vstack([np.zeros((1, m.sum())), np.linalg.norm(np.diff(mem[:, m], axis=0), axis=2)])
    ok = active & np.vstack([np.zeros((1, m.sum()), bool), active[:-1]])
    med = np.array([drift[i][ok[i]].mean() if ok[i].any() else np.nan for i in range(len(months))])
    q1 = np.array([np.percentile(drift[i][ok[i]], 25) if ok[i].any() else np.nan for i in range(len(months))])
    q3 = np.array([np.percentile(drift[i][ok[i]], 75) if ok[i].any() else np.nan for i in range(len(months))])
    ax[0].plot(months, med, color=col, label=lab)
    ax[0].fill_between(months, q1, q3, color=col, alpha=0.15)
    ax[1].plot(months, active.mean(1), color=col, label=lab)
for a in ax[:2]:
    a.axvline(pd.Timestamp("2022-12-31"), color="black", ls="--", lw=0.8)
ax[0].set(title="Monthly memory drift ‖s_i(t) − s_i(t−1m)‖\n(mean, IQR; firms already in the stream)",
          ylabel="memory change per month")
ax[1].set(title="Share of firms with any co-bid event so far", ylabel="share")
ax[0].legend(frameon=False, fontsize=8)
# attention at the validation origin, by type of the neighbour event (seen from the focal firm)
i0 = list(tr["month"]).index("2022-12-31")
att, nbx, val = tr["attn"][i0].astype(np.float32), tr["nb_x"][i0].astype(np.float32), tr["nb_valid"][i0]
cats = {"focal\nfirm won": nbx[..., 2] > 0.5, "partner\nwon": nbx[..., 3] > 0.5,
        "focal lost\nclosely (≤3%)": nbx[..., 7] > 0.5,
        "identity\nlink at t": nbx[..., 11:].sum(-1) > 0.5, "nobody in\npair won": (nbx[..., 2] + nbx[..., 3]) < 0.5}
xs = np.arange(len(cats))
w = 0.38
for j, (g, col, lab) in enumerate(((1, C["D4_cartelnet"], "sanctioned 2023-24"), (0, C["tgn"], "random others"))):
    m = (y_tr == g) & (val.sum(1) >= 3)
    mass = [float((att[m] * c[m]).sum(1).mean()) for c in cats.values()]
    share = [float((c[m] & val[m]).sum(1).mean() / val[m].sum(1).mean()) for c in cats.values()]
    ax[2].bar(xs + (j - 0.5) * w, mass, w, color=col, label=f"{lab}: attention mass")
    ax[2].scatter(xs + (j - 0.5) * w, share, color="black", marker="_", s=200, zorder=3,
                  label="share of last-K events (uniform attention)" if j == 0 else None)
ax[2].set_xticks(xs, list(cats), fontsize=7.5)
ax[2].set(title="Temporal attention over the last K co-bid events\n(validation origin 2022-12-31)",
          ylabel="mean attention mass")
ax[2].set_ylim(0, 0.62)
ax[2].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "f3_temporal_patterns.png", dpi=200)

# ---- F4 paired deltas ------------------------------------------------------------------------------------
pr = [p for p in res["paired"] if p["b"] in ("D4_cartelnet", "D1_mlp") or (p["a"], p["b"]) == ("tgn_tab", "tab")]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, p in enumerate(pr):
    ax.errorbar(p["delta_pr_auc"], i, xerr=[[p["delta_pr_auc"] - p["ci"][0]], [p["ci"][1] - p["delta_pr_auc"]]],
                fmt="o", color=C[p["a"]], capsize=3)
ax.set_yticks(range(len(pr)), [f"{NAME[p['a']]} − {NAME[p['b']]}" for p in pr], fontsize=8)
ax.axvline(0, color="black", lw=0.8)
ax.set(xlabel="paired ΔPR-AUC, test firms (95% cluster-bootstrap CI)", title="Paired comparison, test 2024")
fig.tight_layout()
fig.savefig(FIG / "f4_paired_delta.png", dpi=200)
print("figures written")
