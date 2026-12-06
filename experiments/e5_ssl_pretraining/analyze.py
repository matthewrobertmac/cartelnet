"""
E5 analysis.
    python analyze.py select     -> selection.json (validation-only model selection; needs runs/*.json only)
    python analyze.py report     -> results.json, figures/*.png (needs local firm tables + capstone test scores)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def runs() -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted(RUNS.glob("*.json"))]


def key(j):
    return (j["arch"], j["init"] or "scratch", j["cfg"]["lr"], j["freeze_epochs"], j["pos_frac"], j["mode"])


def grid_table(R):
    g = defaultdict(list)
    for r in R:
        if r["job"]["mode"] == "dev":
            g[key(r["job"])].append(r)
    return g


def select():
    g = grid_table(runs())
    sel = {}
    for arch in ("seq", "cartelnet"):
        sel[arch] = {}
        for kind, inits in (("scratch", ["scratch"]), ("pre", ["main"])):
            cands = [(np.mean([r["val_ap"] for r in v]), k, v) for k, v in g.items()
                     if k[0] == arch and k[1] in inits and k[4] == 1.0 and len(v) >= int(__import__("os").environ.get("MINSEEDS", 3))]
            if not cands:
                continue
            m, k, v = max(cands, key=lambda c: c[0])
            sel[arch][kind] = {"lr": k[2], "freeze": k[3], "val_ap_mean": float(m),
                               "epochs": int(np.median([r["best_epoch"] for r in v]))}
        if "pre" in sel[arch]:
            # strict variant re-uses the configuration selected for the main pre-trained model
            sv = [r for k, v in g.items() if k[0] == arch and k[1] == "strict" for r in v]
            sel[arch]["strict"] = dict(sel[arch]["pre"]) | (
                {"epochs": int(np.median([r["best_epoch"] for r in sv]))} if sv else {})
    (HERE / "selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel, indent=1))


# ───────────────────────────── report ─────────────────────────────
def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from capstone.common import SCO, SEED, TEST, VAL
    from capstone.data import population
    from capstone.labels import clusters
    from capstone.metrics import ap, boot_metric, ci, draws, p_at, recall_at_frac, summary
    from sklearn.metrics import roc_auc_score

    FIG = HERE / "figures"
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    R = runs()
    sel = json.loads((HERE / "selection.json").read_text())
    g = grid_table(R)
    res = {"selection": sel}

    # ---- validation grid ----
    grid = []
    for k, v in sorted(g.items(), key=lambda kv: str(kv[0])):
        a = [r["val_ap"] for r in v]
        grid.append({"arch": k[0], "init": k[1], "lr": k[2], "freeze_epochs": k[3], "pos_frac": k[4],
                     "n_seeds": len(a), "val_ap_mean": float(np.mean(a)), "val_ap_sd": float(np.std(a, ddof=1)) if len(a) > 1 else None,
                     "best_epochs": [r["best_epoch"] for r in v], "minutes_per_run": float(np.mean([r["minutes"] for r in v]))})
    res["val_grid"] = grid

    # ---- test ----
    te = population(TEST)
    y = te.y.to_numpy(float)
    ds = draws(clusters(te), 2000, SEED)

    def ref(name):
        s = pd.read_parquet(SCO / f"test__{name}.parquet").set_index("edrpou").score
        return s.reindex(te.edrpou).to_numpy(float)

    S, src = {}, {}
    for arch in ("seq", "cartelnet"):
        for kind, init in (("scratch", "scratch"), ("pre", "main"), ("strict", "strict")):
            if kind not in sel[arch]:
                continue
            c = sel[arch][kind]
            refit = [r for r in R if r["job"]["mode"] == "refit" and r["job"]["arch"] == arch
                     and (r["job"]["init"] or "scratch") == init]
            dev = g.get((arch, init, c["lr"], c["freeze"], 1.0, "dev"), [])
            use = refit if len(refit) == 3 else dev
            if not use:
                continue
            arrs = [np.load(RUNS / f"{r['job']['id']}__test.npy") for r in use]
            assert all(len(a) == len(y) for a in arrs)
            S[f"{arch}_{kind}"] = np.mean(arrs, 0)
            src[f"{arch}_{kind}"] = {"source": "refit 2018-22" if use is refit else "dev models (train 2018-20)",
                                     "n_seeds": len(use),
                                     "per_seed_test_ap": [ap(y, a) for a in arrs]}
            if use is refit and dev:      # dev-model test scores too, for the record
                S[f"{arch}_{kind}_devmodels"] = np.mean([np.load(RUNS / f"{r['job']['id']}__test.npy") for r in dev], 0)
                src[f"{arch}_{kind}_devmodels"] = {"source": "dev models (train 2018-20)", "n_seeds": len(dev)}
    S["D2_bidseq_transformer"] = ref("D2_bidseq_transformer")
    S["D4_cartelnet"] = ref("D4_cartelnet")
    boots = {k: boot_metric(y, s, ds, ap) for k, s in S.items()}
    test = {}
    for k, s in S.items():
        m = summary(y, s)
        test[k] = {"pr_auc": m["pr_auc"], "pr_auc_ci": ci(boots[k]), "roc_auc": m["roc_auc"], "p@100": m["p@100"],
                   "p@250": m["p@250"], "recall@1%": m["recall@1%"], "recall@5%": m["recall@5%"],
                   "lift_pr_auc": m["lift_pr_auc"], **src.get(k, {"source": "capstone main run"})}
    res["test"] = {"n": int(len(y)), "positives": int(y.sum()), "models": test}

    def pair(a, b):
        d = boots[a] - boots[b]
        return {"a": a, "b": b, "delta": float(ap(y, S[a]) - ap(y, S[b])), "ci": ci(d),
                "p_one_sided_le0": float(np.mean(d <= 0))}

    pairs = []
    for arch, base in (("seq", "D2_bidseq_transformer"), ("cartelnet", "D4_cartelnet")):
        if f"{arch}_pre" in S and f"{arch}_scratch" in S:              # refit vs refit (primary)
            pairs.append(pair(f"{arch}_pre", f"{arch}_scratch"))
        sd = f"{arch}_scratch_devmodels"                                  # dev models vs dev models
        if sd in S:
            if f"{arch}_pre_devmodels" in S:
                pairs.append(pair(f"{arch}_pre_devmodels", sd))
            if f"{arch}_strict" in S:                                     # strict is scored with dev models
                pairs.append(pair(f"{arch}_strict", sd))
            pairs.append(pair(sd, base))
        for kind in ("scratch", "pre", "strict", "pre_devmodels"):
            if f"{arch}_{kind}" in S:
                pairs.append(pair(f"{arch}_{kind}", base))
        if arch == "seq":
            for kind in ("pre", "strict"):
                if f"seq_{kind}" in S:
                    pairs.append(pair(f"seq_{kind}", "D4_cartelnet"))
    res["paired"] = pairs

    # ---- label efficiency (validation) ----
    le = {}
    for kind, init in (("scratch", "scratch"), ("pre", "main")):
        c = sel["seq"][kind]
        le[kind] = {}
        for frac in (0.1, 0.25, 0.5, 1.0):
            v = g.get(("seq", init, c["lr"], c["freeze"], frac, "dev"), [])
            if v:
                a = [r["val_ap"] for r in v]
                le[kind][str(frac)] = {"mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                                       "seeds": a}
    res["label_efficiency_val_seq"] = le
    va = population(VAL)
    res["val_base_rate"] = float(va.y.mean())

    # ---- pre-training ----
    pt = {}
    for v in ("main", "strict"):
        f = HERE / "logs" / f"pretrain_{v}.json"
        if f.exists():
            h = json.loads(f.read_text())
            pt[v] = {"origins": h["origins"], "n_sequences": h["n_sequences"], "n_tokens": h["n_tokens"],
                     "epochs": len(h["epochs"]) - 1, "minutes": h.get("minutes"), "baseline": h["baseline"],
                     "val_initial": h["epochs"][0]["val"], "val_final": h["epochs"][-1]["val"]}
    res["pretraining"] = pt
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float))

    # ---- figures ----
    comp = [("num_mse", "numeric MSE (standardised)"), ("method_ce", "procedure CE"), ("cpv_ce", "CPV CE"),
            ("region_ce", "region CE")]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3))
    for v, col in (("main", "#1f6fb4"), ("strict", "#d9822b")):
        f = HERE / "logs" / f"pretrain_{v}.json"
        if not f.exists():
            continue
        h = json.loads(f.read_text())
        st = h["steps"]
        spe = h["epochs"][1]["step"]
        for ax, (k, t) in zip(axs, comp):
            ax.plot([s["step"] / spe for s in st], [s[k] for s in st], color=col, alpha=0.35, lw=0.8)
            ax.plot([e["epoch"] for e in h["epochs"][1:]], [e["val"][k] for e in h["epochs"][1:]], color=col, lw=1.6,
                    label=f"{v} (held-out)")
            ax.axhline(h["baseline"][k], color="grey", ls="--", lw=0.8)
            ax.set_title(t); ax.set_xlabel("epoch")
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Masked-bid pre-training: reconstruction loss on masked tokens\n"
                 "bold = held-out 2% of sequences (per epoch); faint = train, 200-step mean (with dropout); "
                 "dashed = predicting the marginal", y=1.06, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig1_pretraining_loss.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    for kind, col, lab in (("scratch", "#7f7f7f", "random init"), ("pre", "#1f6fb4", "masked-bid pre-trained")):
        fr = sorted(le[kind], key=float)
        if not fr:
            continue
        x = [float(f) * 100 for f in fr]
        m = np.array([le[kind][f]["mean"] for f in fr]); s = np.array([le[kind][f]["sd"] for f in fr])
        ax.plot(x, m, "o-", color=col, label=lab)
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.15)
    ax.axhline(res["val_base_rate"], color="grey", ls=":", lw=0.8, label="base rate")
    ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.set_xlabel("share of training positives kept (all negatives kept)"); ax.set_ylabel("validation PR-AUC (2022)")
    ax.set_title("Label efficiency, BidSeq Transformer (mean ± sd, 3 seeds)", fontsize=9)
    ax.legend(frameon=False, fontsize=7); fig.tight_layout()
    fig.savefig(FIG / "fig2_label_efficiency.png", bbox_inches="tight"); plt.close(fig)

    names = {"seq_scratch": "Seq, random init", "seq_pre": "Seq, pre-trained (all origins)",
             "seq_strict": "Seq, pre-trained (<=2022)", "D2_bidseq_transformer": "D2 BidSeq (capstone, refit)",
             "cartelnet_scratch": "CartelNet, random seq", "cartelnet_pre": "CartelNet, pre-trained seq (all)",
             "cartelnet_strict": "CartelNet, pre-trained seq (<=2022)", "D4_cartelnet": "D4 CartelNet (capstone, refit)"}
    panels = [("Refit on 2018-22 (capstone protocol)",
               ["seq_scratch", "seq_pre", "D2_bidseq_transformer", "cartelnet_scratch", "cartelnet_pre", "D4_cartelnet"]),
              ("Development models (trained 2018-20)",
               ["seq_scratch_devmodels", "seq_pre_devmodels", "seq_strict", "cartelnet_scratch_devmodels",
                "cartelnet_pre_devmodels", "cartelnet_strict"])]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, (title, order) in zip(axs, panels):
        order = [k for k in order if k in test]
        for i, k in enumerate(order):
            lo, hi = test[k]["pr_auc_ci"]
            col = ("#7f7f7f" if k[0] == "D" else "#d9822b" if "strict" in k else "#1f6fb4" if "_pre" in k else "#2ca02c")
            ax.errorbar(test[k]["pr_auc"], i, xerr=[[test[k]["pr_auc"] - lo], [hi - test[k]["pr_auc"]]], fmt="o",
                        color=col, capsize=3)
            ax.text(hi + 0.001, i, f"{test[k]['pr_auc']:.3f}", va="center", fontsize=7)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([names[k.replace("_devmodels", "")] for k in order]); ax.invert_yaxis()
        ax.axvline(float(y.mean()), color="grey", ls=":", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("test PR-AUC (origin 2024-12-31), 95% cluster-bootstrap CI")
    fig.suptitle("Random vs masked-bid pre-trained sequence encoder (mean logit of 3 seeds; dotted = base rate)",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig3_test_pr_auc.png", bbox_inches="tight"); plt.close(fig)

    # validation grid figure
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for ax, arch in zip(axs, ("seq", "cartelnet")):
        rows = [r for r in grid if r["arch"] == arch and r["pos_frac"] == 1.0 and r["init"] in ("scratch", "main")]
        lab = [f"{'pre' if r['init'] == 'main' else 'scratch'}\nlr {r['lr']:g}\n{'frz2' if r['freeze_epochs'] else 'full'}"
               if r["init"] == "main" else f"scratch\nlr {r['lr']:g}" for r in rows]
        ax.bar(range(len(rows)), [r["val_ap_mean"] for r in rows], yerr=[r["val_ap_sd"] or 0 for r in rows],
               color=["#1f6fb4" if r["init"] == "main" else "#7f7f7f" for r in rows], capsize=2)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels(lab, fontsize=6.5)
        lo = min(r["val_ap_mean"] for r in rows)
        ax.set_ylim(lo * 0.85, max(r["val_ap_mean"] + (r["val_ap_sd"] or 0) for r in rows) * 1.03)
        ax.set_title(f"{'BidSeq (seq-only)' if arch == 'seq' else 'CartelNet'}: validation PR-AUC (3 seeds)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig4_validation_grid.png", bbox_inches="tight"); plt.close(fig)
    print(json.dumps({k: (v["pr_auc"], v["pr_auc_ci"]) for k, v in test.items()}, indent=1))
    print(json.dumps(pairs, indent=1))


if __name__ == "__main__":
    {"select": select, "report": report}[sys.argv[1]]()
