"""
E7 evaluation (CPU, local): metrics with co-defendant-clustered bootstrap CIs, paired comparison with CartelNet,
calibration by risk decile, Kaplan-Meier curves by predicted risk group, figures, results.json.
Predictions are row-aligned with capstone `population(T)`; identifiers are used only to join CartelNet's scores
and never written out.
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
from sklearn.metrics import roc_auc_score  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from capstone.common import FINAL, SCO, SEED, TEST, VAL  # noqa: E402
from capstone.data import population  # noqa: E402
from capstone.labels import clusters  # noqa: E402
from capstone.metrics import ap, ci, draws, p_at, recall_at_frac  # noqa: E402

sys.path.insert(0, str(HERE))
from e7 import ctd_antolini, integrated_brier, surv_targets  # noqa: E402

PRED, FIG = HERE / "preds", HERE / "figures"
FIG.mkdir(exist_ok=True)
B = 1000
MODELS = {"lh_glm": "Logistic-hazard GLM", "cox": "Cox PH (L2)", "lh_mlp": "LH-MLP (Nnet-survival)",
          "lh_tabseq": "LH-MLP + BidSeq Transformer", "lh_cartelnet": "LH-CartelNet (tab+graph+seq)"}
COL = {"lh_glm": "#2a78d6", "cox": "#eb6834", "lh_mlp": "#1baf7a", "lh_tabseq": "#eda100", "lh_cartelnet": "#6250d6", "cartelnet": "#e87ba4",
       "null": "#52514e"}
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "legend.frameon": False})


def null_survival(origins: list[str], K: int) -> np.ndarray:
    """Marginal discrete hazard per quarter pooled over the fitting origins (the 'no-covariate' reference)."""
    ev, risk = np.zeros(8), np.zeros(8)
    for T in origins:
        st = surv_targets(population(T), T)
        for k in range(st["K"]):
            risk[k] += (st["dur"] > k).sum()
            ev[k] += (st["event_k"] == k).sum()
    h = ev / np.maximum(risk, 1)
    return np.cumprod(1 - h[:K])


def km(days: np.ndarray, event: np.ndarray):
    """Kaplan-Meier with Greenwood variance; returns step times, S, lo, hi."""
    o = np.argsort(days)
    d, e = days[o], event[o]
    ts = np.unique(d[e == 1])
    n_at = np.array([(d >= t).sum() for t in ts])
    n_ev = np.array([((d == t) & (e == 1)).sum() for t in ts])
    S = np.cumprod(1 - n_ev / n_at)
    gw = np.cumsum(n_ev / np.maximum(n_at * (n_at - n_ev), 1))
    se = S * np.sqrt(gw)
    return np.r_[0, ts], np.r_[1, S], np.r_[1, np.clip(S - 1.96 * se, 0, 1)], np.r_[1, np.clip(S + 1.96 * se, 0, 1)]


def load_split(T: str, tag: str):
    pop = population(T).reset_index(drop=True)
    st = surv_targets(pop, T)
    preds = {k: np.load(PRED / f"{tag}__{k}.npy") for k in MODELS if (PRED / f"{tag}__{k}.npy").exists()}
    for k, S in preds.items():
        assert S.shape == (len(pop), st["K"]), (k, S.shape)
    return pop, st, preds


def cartelnet_scores(pop: pd.DataFrame, tag: str) -> np.ndarray:
    s = pd.read_parquet(SCO / f"{tag}__D4_cartelnet.parquet")
    m = pop[["edrpou"]].merge(s, on="edrpou", how="left")
    assert m.score.notna().all() and len(m) == len(pop)
    return m.score.to_numpy(float)


def point(ek, S, widths, y):
    F = 1 - S[:, -1]
    return {"c_td": ctd_antolini(ek, S), "ibs": integrated_brier(ek, S, widths), "pr_auc": ap(y, F),
            "roc_auc": float(roc_auc_score(y, F)), "p@100": p_at(y, F, 100), "recall@1%": recall_at_frac(y, F, 0.01),
            "recall@5%": recall_at_frac(y, F, 0.05), "mean_pred_cuminc": float(F.mean()), "observed": float(y.mean())}


def main():
    out = {"design": {"population": "seed_sanctioned == 0 at origin T", "time_unit": "quarter after T",
                      "event": "first AMCU bid-rigging decision after T", "censoring": "administrative, at window end",
                      "bootstrap": f"{B} draws, clusters = co-defendant components (capstone metrics.draws)"}}
    # ------------------------------------------------------------------ validation (point estimates)
    pop_v, st_v, pv = load_split(VAL, "val")
    yv = pop_v.y.to_numpy()
    wv = np.diff(np.r_[0, st_v["edge_days"]])
    out["val"] = {k: point(st_v["event_k"], S, wv, yv) for k, S in pv.items()}
    cn_v = cartelnet_scores(pop_v, "val")
    out["val"]["cartelnet"] = {"c_td_constant_score": ctd_antolini(st_v["event_k"], np.repeat(-cn_v[:, None], 8, 1)),
                               "pr_auc": ap(yv, cn_v)}
    # ------------------------------------------------------------------ test (once)
    pop, st, pt = load_split(TEST, "test")
    y = pop.y.to_numpy()
    ek, K = st["event_k"], st["K"]
    w = np.diff(np.r_[0, st["edge_days"]])
    cn = cartelnet_scores(pop, "test")
    S_null = np.repeat(null_survival(FINAL, K)[None, :], len(pop), 0)
    out["test_info"] = {"n": int(len(pop)), "events": int(y.sum()), "K_quarters": int(K),
                        "events_per_quarter": np.bincount(ek[ek >= 0], minlength=K).tolist(),
                        "last_interval_days": float(w[-1])}
    cl = clusters(pop)
    ds = draws(cl, B, SEED)
    res = {}
    allS = dict(pt) | {"null": S_null}
    for k, S in allS.items():
        r = point(ek, S, w, y)
        F = 1 - S[:, -1]
        bc = np.array([ctd_antolini(ek[i], S[i]) for i in ds])
        bi = np.array([integrated_brier(ek[i], S[i], w) for i in ds])
        bp = np.array([ap(y[i], F[i]) for i in ds])
        r |= {"c_td_ci": ci(bc), "ibs_ci": ci(bi), "pr_auc_ci": ci(bp)}
        if k != "null":
            bpc = np.array([ap(y[i], cn[i]) for i in ds])
            dlt = bp - bpc
            r["delta_pr_auc_vs_cartelnet"] = ap(y, F) - ap(y, cn)
            r["delta_pr_auc_vs_cartelnet_ci"] = ci(dlt)
            r["delta_pr_auc_vs_cartelnet_p"] = float(min(1, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean())))
        res[k] = r
        res[k]["_boot_ctd"] = bc
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items() if not a.startswith("_")})
    bcn = np.array([ctd_antolini(ek[i], np.repeat(-cn[i][:, None], K, 1)) for i in ds])
    res["cartelnet"] = {"pr_auc": ap(y, cn), "pr_auc_ci": ci([ap(y[i], cn[i]) for i in ds]),
                        "roc_auc": float(roc_auc_score(y, cn)), "p@100": p_at(y, cn, 100),
                        "recall@1%": recall_at_frac(y, cn, 0.01), "recall@5%": recall_at_frac(y, cn, 0.05),
                        "c_td_constant_score": ctd_antolini(ek, np.repeat(-cn[:, None], K, 1)), "c_td_ci": ci(bcn),
                        "note": "CartelNet score is time-invariant, so its C-td equals Harrell's C of the score"}
    # paired C-td differences of the neural models vs baselines
    for a in ("lh_mlp", "lh_tabseq", "lh_cartelnet"):
        if a not in res:
            continue
        for b in ("cox", "lh_glm"):
            dd = res[a]["_boot_ctd"] - res[b]["_boot_ctd"]
            res[a][f"delta_c_td_vs_{b}"] = res[a]["c_td"] - res[b]["c_td"]
            res[a][f"delta_c_td_vs_{b}_ci"] = ci(dd)
        dd = res[a]["_boot_ctd"] - bcn
        res[a]["delta_c_td_vs_cartelnet"] = res[a]["c_td"] - res["cartelnet"]["c_td_constant_score"]
        res[a]["delta_c_td_vs_cartelnet_ci"] = ci(dd)
    for k in res:
        res[k].pop("_boot_ctd", None)
    out["test"] = res
    # sensitivity: development models (trained on 2018-20 only, early-stopped on val) scored on test, no refit
    _, _, ptd = load_split(TEST, "testdev")
    cnd = cartelnet_scores(pop, "testdev")
    bcnd = np.array([ap(y[i], cnd[i]) for i in ds])
    rd = {"cartelnet": {"pr_auc": ap(y, cnd), "pr_auc_ci": ci(bcnd),
                        "c_td_constant_score": ctd_antolini(ek, np.repeat(-cnd[:, None], K, 1))}}
    for k, S in ptd.items():
        F = 1 - S[:, -1]
        bp = np.array([ap(y[i], F[i]) for i in ds])
        bc = np.array([ctd_antolini(ek[i], S[i]) for i in ds])
        rd[k] = point(ek, S, w, y) | {"c_td_ci": ci(bc), "pr_auc_ci": ci(bp),
                                      "delta_pr_auc_vs_cartelnet_testdev": ap(y, F) - ap(y, cnd),
                                      "delta_pr_auc_vs_cartelnet_testdev_ci": ci(bp - bcnd)}
        print("testdev", k, round(rd[k]["c_td"], 4), rd[k]["c_td_ci"], round(rd[k]["pr_auc"], 4), rd[k]["pr_auc_ci"])
    out["testdev_no_refit"] = rd
    best = max(pt, key=lambda k: out["val"][k]["c_td"])
    out["selected_by_val_ctd"] = best

    # ------------------------------------------------------------------ calibration by decile (test, cumulative incidence at window end)
    cal = {}
    for k, S in pt.items():
        F = 1 - S[:, -1]
        dec = pd.qcut(pd.Series(F).rank(method="first"), 10, labels=False).to_numpy()
        rows = []
        for q in range(10):
            m = dec == q
            rows.append({"decile": q + 1, "n": int(m.sum()), "pred": float(F[m].mean()), "obs": float(y[m].mean()),
                         "events": int(y[m].sum())})
        cal[k] = rows
    out["calibration_deciles_test"] = cal
    # ------------------------------------------------------------------ KM by predicted risk group (selected model + CartelNet)
    Fb = 1 - pt[best][:, -1]
    days, evt = st["days"], st["event"].astype(int)
    groups = {}
    km_res = {}
    for name, score in ((best, Fb), ("cartelnet", cn)):
        r = np.argsort(np.argsort(-score, kind="stable"), kind="stable")
        n = len(score)
        g = np.where(r < round(0.01 * n), "top 1%", np.where(r < round(0.05 * n), "top 1-5%", "rest (95%)"))
        groups[name] = g
        km_res[name] = {}
        for lab in ("top 1%", "top 1-5%", "rest (95%)"):
            m = g == lab
            t_, S_, lo, hi = km(days[m], evt[m])
            km_res[name][lab] = {"n": int(m.sum()), "events": int(evt[m].sum()),
                                 "cum_incidence_end": float(1 - S_[-1]), "ci": [float(1 - hi[-1]), float(1 - lo[-1])],
                                 "pred_cum_incidence_end": float(Fb[m].mean()) if name == best else None}
    out["km_groups_test"] = km_res

    # ================================================================== figures
    order = [k for k in MODELS if k in pt]
    # Fig 1: C-td and IBS (test, CIs)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"wspace": 1.0})
    labs = [MODELS[k] for k in order] + ["CartelNet (static score)"]
    keys = order + ["cartelnet"]
    for j, (met, title) in enumerate((("c_td", "Antolini C-td"),
                                      ("pr_auc", "PR-AUC, P(event by 2026-09-21)"))):
        a = ax[j]
        for i, k in enumerate(keys):
            r = res[k]
            v = r["c_td_constant_score"] if (met == "c_td" and k == "cartelnet") else r[met]
            lo, hi = r[f"{met}_ci"]
            a.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", ms=8, color=COL[k], capsize=3, lw=2)
            a.text(hi, i + 0.22, f" {v:.3f}", color=INK, fontsize=9, va="bottom")
        a.set_yticks(range(len(keys)), labs if j == 0 else [""] * len(keys))
        a.invert_yaxis()
        a.set_title(title, fontsize=10, loc="left")
        if met == "pr_auc":
            a.axvline(y.mean(), color=INK2, ls=":", lw=1)
            a.text(y.mean(), -0.6, " base rate", color=INK2, fontsize=8)
    a = ax[2]
    for i, k in enumerate(order + ["null"]):
        r = res[k]
        lo, hi = r["ibs_ci"]
        a.errorbar(r["ibs"] * 1e3, i, xerr=[[(r["ibs"] - lo) * 1e3], [(hi - r["ibs"]) * 1e3]], fmt="o", ms=8,
                   color=COL[k], capsize=3, lw=2)
    a.set_yticks(range(len(order) + 1), [MODELS[k] for k in order] + ["No covariates (pooled KM)"])
    a.invert_yaxis()
    a.set_title("IBS ×1000 (lower = better)", fontsize=10, loc="left")
    fig.suptitle(f"E7 test origin 2024-12-31: n = {len(y):,} firms, {int(y.sum())} first sanctions in 7 quarters; "
                 f"95% CIs, {B} co-defendant-cluster bootstrap draws", fontsize=10, x=0.01, ha="left")
    fig.subplots_adjust(left=0.16, right=0.97, top=0.82, bottom=0.1)
    fig.savefig(FIG / "fig1_discrimination_test.png", dpi=200)
    plt.close(fig)

    # Fig 2: calibration by decile (log scale)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    for k in order:
        c = pd.DataFrame(cal[k])
        a.plot(c.pred * 100, np.maximum(c.obs, 1e-4) * 100, "-o", color=COL[k], lw=2, ms=5, label=MODELS[k])
    lim = [0.02, 20]
    a.plot(lim, lim, color=INK2, lw=1, ls="--")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("Predicted cumulative incidence by window end (%)")
    a.set_ylabel("Observed (%)")
    a.set_title("Calibration by predicted-risk decile, test", fontsize=10, loc="left")
    a.legend(fontsize=8, loc="upper left")
    # population-level cumulative incidence over quarters
    a = ax[1]
    edges = np.r_[0, st["edge_days"]] / 30.44
    obs = np.r_[0, [((ek >= 0) & (ek <= q)).mean() for q in range(K)]]
    a.plot(edges, obs * 100, color=INK, lw=2.5, label="Observed")
    for k in order:
        a.plot(edges, np.r_[0, (1 - pt[k]).mean(0)] * 100, color=COL[k], lw=2, label=MODELS[k])
    a.plot(edges, np.r_[0, 1 - S_null[0]] * 100, color=COL["null"], lw=1.5, ls="--", label="No covariates (pooled KM)")
    a.set_xlabel("Months after origin (2024-12-31)")
    a.set_ylabel("Mean cumulative incidence (%)")
    a.set_title("Predicted vs observed incidence over time, test", fontsize=10, loc="left")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_calibration_test.png", dpi=200)
    plt.close(fig)

    # Fig 3: KM curves by risk group
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    gcol = {"top 1%": "#e34948", "top 1-5%": "#eda100", "rest (95%)": "#2a78d6"}
    for a, name, title in ((ax[0], best, f"{MODELS[best]} (selected on val C-td)"), (ax[1], "cartelnet", "CartelNet D4 score")):
        for lab in ("top 1%", "top 1-5%", "rest (95%)"):
            m = groups[name] == lab
            t_, S_, lo, hi = km(days[m], evt[m])
            a.step(t_ / 30.44, (1 - S_) * 100, where="post", color=gcol[lab], lw=2,
                   label=f"{lab}: n={m.sum():,}, events={evt[m].sum()}")
            a.fill_between(t_ / 30.44, (1 - hi) * 100, (1 - lo) * 100, step="post", color=gcol[lab], alpha=0.15, lw=0)
        a.set_title(title, fontsize=10, loc="left")
        a.set_xlabel("Months after origin (2024-12-31)")
        a.legend(fontsize=8, loc="upper left")
    ax[0].set_ylabel("Cumulative incidence, 1 − KM (%)")
    fig.suptitle("Kaplan–Meier by predicted-risk group, test (95% Greenwood bands)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_km_risk_groups_test.png", dpi=200)
    plt.close(fig)

    # Fig 4: Brier score and AUC per quarter
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    q = np.arange(1, K + 1)
    for k in order + ["null"]:
        S = allS[k]
        occ = (ek[:, None] >= 0) & (ek[:, None] <= np.arange(K)[None, :])
        bs = ((occ - (1 - S)) ** 2).mean(0)
        occn = occ
        bsn = ((occn - (1 - S_null)) ** 2).mean(0)
        if k == "null":
            continue
        ax[0].plot(q, 100 * (1 - bs / bsn), "-o", color=COL[k], lw=2, ms=5, label=MODELS.get(k, "No covariates (pooled KM)"))
        if True:
            auc = [roc_auc_score(occ[:, j], 1 - S[:, j]) for j in range(K)]
            ax[1].plot(q, auc, "-o", color=COL[k], lw=2, ms=5, label=MODELS[k])
    auc_cn = [roc_auc_score((ek >= 0) & (ek <= j), cn) for j in range(K)]
    ax[1].plot(q, auc_cn, "--o", color=COL["cartelnet"], lw=2, ms=5, label="CartelNet (static score)")
    ax[0].axhline(0, color=INK2, lw=1)
    ax[0].set_title("Brier skill vs no-covariate model at end of quarter (%)", fontsize=10, loc="left")
    ax[1].set_title("Cumulative/dynamic ROC-AUC at end of quarter", fontsize=10, loc="left")
    for a, loc in zip(ax, ("upper left", "lower left")):
        a.set_xlabel("Quarter after origin")
        a.legend(fontsize=7.5, loc=loc)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_time_dependent_test.png", dpi=200)
    plt.close(fig)

    for p in ("_boot_ctd",):
        pass
    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print("selected", best)


if __name__ == "__main__":
    main()
