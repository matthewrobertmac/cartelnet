"""
E6 analysis: selection of c on validation, the single test evaluation, paired cluster-bootstrap deltas,
c-sensitivity, calibration of the implied P(collusion), figures and results.json.
No firm identifiers are written (main-run scores are aligned by row order, which is checked).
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from capstone.common import SEED, TEST, VAL  # noqa: E402
from capstone.data import population  # noqa: E402
from capstone.labels import clusters  # noqa: E402
from capstone.metrics import ap, ci, draws, p_at, recall_at_frac  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

SCO, LOG, FIG = HERE / "scores", HERE / "logs", HERE / "figures"
FIG.mkdir(exist_ok=True)
B = 2000
CS = [1.0, 0.5, 0.25, 0.1]
ARCH_LABEL = {"mlp": "MLP", "cartelnet": "CartelNet"}
MAIN = {"mlp": "D1_mlp", "cartelnet": "D4_cartelnet"}
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"bce": "#4C566A", "nnpu": "#D08770", "nnpuw": "#B48EAD", "upu": "#5E81AC", "pubag": "#A3BE8C", "main": "#2E3440"}


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def vkey(v):
    return v.replace(":", "_c")


def load_seeds(split, arch, v):
    fs = sorted(SCO.glob(f"{split}__{arch}__{vkey(v)}__s*.npy"))
    return [np.load(f).astype(float) for f in fs]


def main():
    va, te = population(VAL), population(TEST)
    yv, yt = va.y.to_numpy().astype(float), te.y.to_numpy().astype(float)
    ds_t = draws(clusters(te), B, SEED + 1)
    ds_v = draws(clusters(va), B, SEED)

    def main_scores(split, name, frame):
        d = pd.read_parquet(ROOT / "outputs" / "scores" / f"{split}__{name}.parquet")
        assert (d.edrpou.to_numpy() == frame.edrpou.to_numpy()).all(), "row order mismatch"
        return d.score.to_numpy(float)

    # ---------------- development: validation AP per variant ----------------
    dev = {}
    for f in sorted(LOG.glob("dev__*.json")):
        d = json.loads(f.read_text())
        arch, v = d["arch"], d["variant"]
        sv = load_seeds("val", arch, v)
        dev[(arch, v)] = {"pi": d["pi"], "val_ap_seeds": [r["val_ap"] for r in d["seeds"]],
                          "val_ap_mean": float(np.mean([r["val_ap"] for r in d["seeds"]])),
                          "val_ap_sd": float(np.std([r["val_ap"] for r in d["seeds"]], ddof=1)) if len(d["seeds"]) > 1 else 0.0,
                          "val_ap_ensemble": ap(yv, np.mean(sv, 0)),
                          "best_epochs": [r["best_epoch"] for r in d["seeds"]],
                          "nn_correction_share": float(np.mean([r["nn_correction_share"] for r in d["seeds"]])),
                          "minutes": float(sum(r["minutes"] for r in d["seeds"]))}
    archs = sorted({a for a, _ in dev}, key=lambda a: list(ARCH_LABEL).index(a))

    # c selection on validation (mean seed AP)
    chosen = {}
    for a in archs:
        for k in ("nnpu", "upu", "nnpuw"):
            cand = [(c, dev[(a, f"{k}:{c}")]["val_ap_mean"]) for c in CS if (a, f"{k}:{c}") in dev]
            if k == "upu" and (a, "upu:1.0") not in dev and (a, "nnpu:1.0") in dev:
                pass                                       # uPU at c=1 equals unweighted BCE (not run separately)
            if cand:
                chosen[(a, k)] = max(cand, key=lambda t: t[1])[0]
            lt1 = [t for t in cand if t[0] < 1]
            if k == "nnpu" and lt1:
                chosen[(a, "nnpu_lt1")] = max(lt1, key=lambda t: t[1])[0]

    # ---------------- test (evaluated once, here) ----------------
    models, src = {}, {}
    for a in archs:
        for name, v in (("BCE control", "bce"), (f"nnPU (c={chosen.get((a, 'nnpu'))})", f"nnpu:{chosen.get((a, 'nnpu'))}"),
                        (f"uPU (c={chosen.get((a, 'upu'))})", f"upu:{chosen.get((a, 'upu'))}"),
                        (f"nnPU (c={chosen.get((a, 'nnpu_lt1'))}, best c<1)", f"nnpu:{chosen.get((a, 'nnpu_lt1'))}"),
                        (f"nnPU-w (c={chosen.get((a, 'nnpuw'))}, pos-weighted)", f"nnpuw:{chosen.get((a, 'nnpuw'))}")):
            if (a, v) not in dev:
                continue
            if "best c<1" in name and chosen.get((a, "nnpu_lt1")) == chosen.get((a, "nnpu")):
                continue
            st = load_seeds("test", a, v)
            kind = "refit 2018-22"
            if len(st) < 3:
                st, kind = load_seeds("testdev", a, v), "dev models 2018-20"
            if st:
                key = f"E6 {ARCH_LABEL[a]} {name}" + (" [dev models]" if kind.startswith("dev") else "")
                models[key] = np.mean(st, 0)
                src[key] = {"arch": a, "variant": v, "scores": kind, "n_seeds": len(st)}
    if (SCO / "test__lgb_pubag.npy").exists():
        models["E6 PU-bagging LightGBM"] = np.load(SCO / "test__lgb_pubag.npy").astype(float)
        src["E6 PU-bagging LightGBM"] = {"arch": "lgb", "variant": "pubag", "scores": "refit 2018-22"}
    ref = {"D1 MLP (capstone, BCE)": main_scores("test", "D1_mlp", te),
           "D4 CartelNet (capstone, BCE-pw)": main_scores("test", "D4_cartelnet", te),
           "B5 LightGBM (capstone)": main_scores("test", "B5_lightgbm", te)}
    allm = ref | models

    rows = []
    for k, s in allm.items():
        bt = np.array([ap(yt[i], s[i]) for i in ds_t])
        lo, hi = ci(bt)
        rows.append({"model": k, "pr_auc": ap(yt, s), "pr_auc_lo": lo, "pr_auc_hi": hi, "roc_auc": roc_auc_score(yt, s),
                     "p@100": p_at(yt, s, 100), "p@250": p_at(yt, s, 250), "recall@1%": recall_at_frac(yt, s, 0.01),
                     "recall@5%": recall_at_frac(yt, s, 0.05), "_boot": bt})
    tab = pd.DataFrame(rows)
    boots = dict(zip(tab.model, tab.pop("_boot")))
    tab["lift"] = tab.pr_auc / yt.mean()
    tab.to_csv(HERE / "test_metrics.csv", index=False)

    def paired(k, r):
        d = boots[k] - boots[r]
        lo, hi = ci(d)
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        return {"model": k, "vs": r, "delta_pr_auc": float(ap(yt, allm[k]) - ap(yt, allm[r])), "lo": lo, "hi": hi,
                "p_boot": float(min(1.0, p))}

    pr = []
    for k in models:
        a = src[k]["arch"]
        if a in MAIN:
            pr.append(paired(k, "D1 MLP (capstone, BCE)" if a == "mlp" else "D4 CartelNet (capstone, BCE-pw)"))
            if a == "mlp":
                pr.append(paired(k, "D4 CartelNet (capstone, BCE-pw)"))
            ctrl = f"E6 {ARCH_LABEL[a]} BCE control"
            if k != ctrl and ctrl in models:
                pr.append(paired(k, ctrl))
            if src[k]["scores"].startswith("dev"):         # like-for-like: against the dev-model BCE control
                if f"E6 {ARCH_LABEL[a]} BCE control [dev models]" not in boots:
                    ctl_dev = np.mean(load_seeds("testdev", a, "bce"), 0)
                    allm[f"E6 {ARCH_LABEL[a]} BCE control [dev models]"] = ctl_dev
                    boots[f"E6 {ARCH_LABEL[a]} BCE control [dev models]"] = np.array([ap(yt[i], ctl_dev[i]) for i in ds_t])
                pr.append(paired(k, f"E6 {ARCH_LABEL[a]} BCE control [dev models]"))
        else:
            pr.append(paired(k, "B5 LightGBM (capstone)"))
            pr.append(paired(k, "D4 CartelNet (capstone, BCE-pw)"))
    ptab = pd.DataFrame(pr)
    ptab.to_csv(HERE / "test_paired.csv", index=False)

    # ---------------- c sensitivity (validation + dev-model test scores) ----------------
    sens = []
    for (a, v), d in dev.items():
        if v.startswith(("bce",)):
            c = None
        else:
            c = float(v.split(":")[1])
        tds = load_seeds("testdev", a, v)
        sens.append({"arch": a, "variant": v, "loss": v.split(":")[0], "c": c, "pi": d["pi"],
                     "val_ap_mean": d["val_ap_mean"], "val_ap_sd": d["val_ap_sd"], "val_ap_ensemble": d["val_ap_ensemble"],
                     "testdev_ap_mean": float(np.mean([ap(yt, s) for s in tds])),
                     "testdev_ap_sd": float(np.std([ap(yt, s) for s in tds], ddof=1)),
                     "testdev_ap_ensemble": ap(yt, np.mean(tds, 0)),
                     "testdev_mean_sigmoid": float(np.mean(sig(np.mean(tds, 0)))),
                     "nn_correction_share": d["nn_correction_share"], "best_epochs": d["best_epochs"]})
    sens = pd.DataFrame(sens)
    sens.to_csv(HERE / "c_sensitivity.csv", index=False)

    # ---------------- calibration of the implied P(collusion) ----------------
    cal_rows, rel = [], {}
    base_te = yt.mean()
    for (a, v) in dev:
        tds = load_seeds("testdev", a, v)
        z = np.mean(tds, 0)
        p = sig(z)
        c = float(v.split(":")[1]) if ":" in v else 1.0
        q = np.clip(c * p, 0, 1)                      # implied P(labelled) = c * P(collusion) under SCAR
        bins = np.minimum((pd.Series(q).rank(pct=True, method="first").to_numpy() * 10).astype(int), 9)
        obs = np.array([yt[bins == b].mean() for b in range(10)])
        pred = np.array([q[bins == b].mean() for b in range(10)])
        rel[(a, v)] = (pred, obs)
        cal_rows.append({"arch": a, "variant": v, "pi_assumed": dev[(a, v)]["pi"],
                         "mean_p_collusion": float(p.mean()), "median_p_collusion": float(np.median(p)),
                         "p99_p_collusion": float(np.quantile(p, 0.99)), "share_p_gt_0.5": float((p > 0.5).mean()),
                         "mean_implied_label_prob": float(q.mean()), "observed_label_rate": float(base_te),
                         "ece_label": float(np.sum(np.abs(pred - obs)) / 10),
                         "brier_label": float(np.mean((q - yt) ** 2)),
                         "top_decile_obs": float(obs[9]), "top_decile_pred": float(pred[9])})
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(HERE / "calibration.csv", index=False)

    # ---------------- figures ----------------
    # 1. c sensitivity
    fig, axes = plt.subplots(2, len(archs), figsize=(5 * len(archs), 6.6), sharex=True, squeeze=False)
    for j, a in enumerate(archs):
        for i, (col, lab) in enumerate((("val_ap", "Validation 2022 PR-AUC"), ("testdev_ap", "Test 2024 PR-AUC (dev models)"))):
            ax = axes[i, j]
            for k in ("nnpu", "upu", "nnpuw"):
                s = sens[(sens.arch == a) & (sens.loss == k)].sort_values("c")
                if (a, "upu:1.0") not in dev and k == "upu" and (a, "nnpu:1.0") in dev:
                    s = pd.concat([s, sens[(sens.arch == a) & (sens.variant == "nnpu:1.0")]]).sort_values("c")
                ax.errorbar(s.c, s[f"{col}_mean"], yerr=s[f"{col}_sd"], marker="o", capsize=3, color=COL[k],
                            label={"nnpu": "nnPU", "upu": "uPU", "nnpuw": "nnPU, positive-weighted"}[k])
            b = sens[(sens.arch == a) & (sens.variant == "bce")]
            if len(b):
                m, sd = b[f"{col}_mean"].iloc[0], b[f"{col}_sd"].iloc[0]
                ax.axhline(m, color=COL["bce"], ls="--", lw=1, label="BCE control (tuned loss)")
                ax.axhspan(m - sd, m + sd, color=COL["bce"], alpha=0.12, lw=0)
            ax.set_xscale("log")
            ax.set_xticks(CS)
            ax.set_xticklabels([f"{c:g}" for c in CS])
            ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(f"{ARCH_LABEL[a]}")
            if i == 1:
                ax.set_xlabel("assumed label frequency c   (π = base rate / c)")
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Sensitivity to the assumed label frequency c (mean ± sd over 3 seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_c_sensitivity.png")
    plt.close(fig)

    # 2. test PR-AUC comparison
    t2 = tab.copy()
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t2) + 1.2))
    yy = np.arange(len(t2))[::-1]
    colors = [COL["main"] if m in ref else COL["nnpuw"] if "nnPU-w" in m else COL["nnpu"] if "nnPU" in m else COL["upu"] if "uPU" in m
              else COL["pubag"] if "bagging" in m else COL["bce"] for m in t2.model]
    ax.errorbar(t2.pr_auc, yy, xerr=[t2.pr_auc - t2.pr_auc_lo, t2.pr_auc_hi - t2.pr_auc], fmt="none", ecolor="#999", capsize=3)
    ax.scatter(t2.pr_auc, yy, c=colors, zorder=3, s=36)
    ax.set_yticks(yy)
    ax.set_yticklabels(t2.model, fontsize=9)
    ax.axvline(yt.mean(), color="#bbb", ls=":", lw=1)
    ax.text(yt.mean(), yy[-1] - 0.7, " random", color="#888", fontsize=8, va="center")
    ax.set_xlabel("Test 2024 PR-AUC (95% cluster-bootstrap CI)")
    ax.set_title("Test PR-AUC: PU-trained models vs capstone BCE models")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_test_prauc.png")
    plt.close(fig)

    # 3. distribution of implied P(collusion)
    fig, axes = plt.subplots(1, len(archs), figsize=(5.2 * len(archs), 3.8), squeeze=False)
    for j, a in enumerate(archs):
        ax = axes[0, j]
        bins = np.linspace(-4.5, 0, 46)
        for v, lab, col in (("bce", "BCE control", COL["bce"]), (f"nnpu:{chosen.get((a, 'nnpu'))}", None, COL["nnpu"]),
                            ("nnpu:0.1", "nnPU c=0.1", "#BF616A"), (f"upu:{chosen.get((a, 'upu'))}", None, COL["upu"])):
            tds = load_seeds("testdev", a, v)
            if not tds:
                continue
            p = sig(np.mean(tds, 0))
            lab = lab or ("nnPU" if v.startswith("nn") else "uPU") + f" c={v.split(':')[1]} (selected)"
            ax.hist(np.log10(np.clip(p, 1e-5, 1)), bins=bins, histtype="step", lw=1.6, color=col, label=lab, density=True)
        ax.axvline(np.log10(yt.mean()), color="#888", ls=":", lw=1)
        ax.set_xlabel("log10 implied P(collusion), test 2024 firms (dev models)")
        ax.set_ylabel("density")
        ax.set_title(ARCH_LABEL[a])
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_score_distributions.png")
    plt.close(fig)

    # 4. reliability (implied label probability c * P(collusion) vs observed test label rate, deciles)
    fig, axes = plt.subplots(1, len(archs), figsize=(5 * len(archs), 4.2), squeeze=False)
    for j, a in enumerate(archs):
        ax = axes[0, j]
        mx = 0
        for v, col in (("bce", COL["bce"]), (f"nnpu:{chosen.get((a, 'nnpu'))}", COL["nnpu"]), ("nnpu:0.1", "#BF616A"),
                       (f"upu:{chosen.get((a, 'upu'))}", COL["upu"])):
            if (a, v) not in rel:
                continue
            pred, obs = rel[(a, v)]
            ax.plot(pred, obs, marker="o", color=col, label=v.replace(":", " c=").replace("bce", "BCE control"))
            mx = max(mx, pred.max(), obs.max())
        ax.plot([0, mx], [0, mx], color="#bbb", ls="--", lw=1)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("predicted P(labelled) = c · P(collusion), decile mean")
        ax.set_ylabel("observed sanction rate (test 2024)")
        ax.set_title(ARCH_LABEL[a])
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Calibration by decile (dev models; test labels cover 21 months vs 24 in training)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_calibration.png")
    plt.close(fig)

    # ---------------- results.json ----------------
    pub = json.loads((LOG / "pu_bagging.json").read_text()) if (LOG / "pu_bagging.json").exists() else None
    res = {
        "experiment": "E6 positive-unlabelled learning (nnPU / uPU)",
        "test_population": {"n": int(len(yt)), "positives": int(yt.sum()), "base_rate": float(yt.mean())},
        "val_population": {"n": int(len(yv)), "positives": int(yv.sum())},
        "bootstrap": {"B": B, "cluster": "co-defendant component (capstone.labels.clusters)"},
        "chosen_c_on_validation": {f"{a}:{k}": c for (a, k), c in chosen.items()},
        "test": tab.set_index("model").to_dict("index"),
        "test_score_source": src,
        "paired_test": ptab.to_dict("records"),
        "c_sensitivity": sens.to_dict("records"),
        "calibration_testdev": cal.to_dict("records"),
        "pu_bagging": pub,
    }
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(sens.drop(columns=["best_epochs"]).to_string(float_format=lambda v: f"{v:.4f}"))
    print(tab.to_string(float_format=lambda v: f"{v:.4f}"))
    print(ptab.to_string(float_format=lambda v: f"{v:+.4f}"))
    print(cal.to_string(float_format=lambda v: f"{v:.4f}"))
    print("chosen", chosen)


if __name__ == "__main__":
    main()
