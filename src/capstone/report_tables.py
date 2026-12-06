"""Generate report/numbers.tex and report/tab_*.tex from the pipeline outputs (no number is typed by hand)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import OUT, ROOT, TAB, TEST, TRAIN, VAL, FINAL, read_metrics, read_part
from .data import ALL, panel, population
from .labels import decisions

R = ROOT / "report"
LABEL = {"B0_activity_lr": "Activity-only LR", "B1_logreg": "Logistic regression", "B2_naive_bayes": "Naive Bayes",
         "B3_redflag": "Red-flag index", "B4_random_forest": "Random forest", "B5_lightgbm": "LightGBM",
         "B6_lightgbm_no_identity": "LightGBM $-$ identity", "D1_mlp": "MLP", "D2_bidseq_transformer": "BidSeq Transformer",
         "D3_firm_gnn": "Firm GNN (R-GCN)", "D4_cartelnet": "\\textbf{CartelNet}", "A1_cartelnet_no_identity": "CartelNet $-$ identity",
         "A2_cartelnet_no_graph": "CartelNet $-$ graph", "E1_cartelnet_lgbm": "CartelNet + LightGBM"}


def cmd(name, val):
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def results_table(df: pd.DataFrame, caption: str, label: str, models=None) -> str:
    if models:
        df = df.set_index("model").reindex([m for m in models if m in set(df.model)]).reset_index()
    body = []
    for _, r in df.iterrows():
        body.append(f"{LABEL.get(r.model, r.model)} & {r.kind} & {r.pr_auc:.4f} & [{r.pr_auc_lo:.3f}, {r.pr_auc_hi:.3f}] & "
                    f"{r.lift_pr_auc:.1f}$\\times$ & {r.roc_auc:.3f} & {r['p@100']:.2f} & {r['p@250']:.3f} & {r['p@500']:.3f} & "
                    f"{r['recall@1%']:.3f} & {r['recall@5%']:.3f} \\\\")
    return ("\\begin{table}[H]\\centering\\footnotesize\n\\caption{" + caption + "}\\label{" + label + "}\n"
            "\\resizebox{\\linewidth}{!}{\\begin{tabular}{llcccccccc c}\\toprule\n"
            "Model & Type & PR-AUC & 95\\% CI & Lift & ROC & P@100 & P@250 & P@500 & R@1\\% & R@5\\% \\\\\\midrule\n"
            + "\n".join(body) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")


def run() -> None:
    m = read_metrics()
    pops = m["populations"]
    dec = decisions()
    te_pop = pops[TEST]
    tr = panel(TRAIN)
    fi = panel(FINAL)
    out = ""
    out += cmd("NBidsM", f"{m['build_tables']['bids'] / 1e6:.1f}")
    out += cmd("NLotsM", f"{m['build_tables']['lots'] / 1e6:.1f}")
    out += cmd("NDecisions", f"{dec.dec_id.nunique():,}")
    out += cmd("NSanctionedFirms", f"{dec.edrpou.nunique():,}")
    out += cmd("NFeatures", f"{len(ALL)}")
    out += cmd("TestN", f"{te_pop['population']:,}")
    out += cmd("TestPos", f"{te_pop['positives']:,}")
    out += cmd("TestCases", f"{te_pop['positive_components']:,}")
    out += cmd("TestBase", f"{te_pop['base_rate'] * 100:.1f}\\%")
    out += cmd("TrainN", f"{len(tr):,}")
    out += cmd("TrainPos", f"{int(tr.y.sum()):,}")
    out += cmd("ValN", f"{pops[VAL]['population']:,}")
    out += cmd("ValPos", f"{pops[VAL]['positives']:,}")
    out += cmd("FinalN", f"{len(fi):,}")
    seqlen = pd.read_parquet(TAB / "eda_graph_val.parquet")
    sl = seqlen.loc[seqlen["pop"], "seq_len"]
    out += cmd("SeqMedian", f"{int(sl.median())}")
    out += cmd("SeqTrunc", f"{(sl >= 128).mean() * 100:.1f}\\%")
    tun = read_part("tuning")
    out += cmd("TuneTrials", ", ".join(f"{k.upper() if k == 'mlp' else {'seq': 'Transformer', 'gnn': 'GNN', 'cartelnet': 'CartelNet'}.get(k, k)} {v['trials']}"
                                       for k, v in tun.items()))
    (R / "numbers.tex").write_text(out)

    # hyper-parameter table
    fin = read_part("final")
    rows = []
    keys = ["hidden", "d_seq", "seq_layers", "heads", "gnn_layers", "dropout", "lr", "weight_decay", "batch_size", "loss"]
    names = {"D1_mlp": ("MLP", "mlp"), "D2_bidseq_transformer": ("BidSeq Transformer", "seq"),
             "D3_firm_gnn": ("Firm GNN", "gnn"), "D4_cartelnet": ("CartelNet", "cartelnet")}
    from .tune import RELEVANT
    for k, (lab, arch) in names.items():
        if k not in fin:
            continue
        cfg = fin[k]["cfg"]
        rel = RELEVANT[arch]
        cells = []
        for kk in keys:
            v = cfg.get(kk)
            if kk not in rel:
                cells.append("--")
            elif kk == "lr":
                cells.append(f"{v:.1e}")
            elif kk == "weight_decay":
                cells.append(f"{v:.0e}")
            else:
                cells.append(str(v).replace("_", "\\_"))
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {fin[k]['params']:,} & {tun[arch]['best_val_ap']:.4f} & "
                    f"{fin[k]['final_epochs']} \\\\")
    (R / "tab_hparams.tex").write_text(
        "\\begin{table}[H]\\centering\\scriptsize\n\\caption{Selected hyper-parameters (random search on validation PR-AUC), "
        "parameter counts, best validation PR-AUC of the search, and refit epochs.}\\label{tab:hparams}\n"
        "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lcccccccccc rcc}\\toprule\n"
        "Model & hidden & $d_{seq}$ & seq L & heads & GNN L & dropout & lr & wd & batch & loss & params & val AP & epochs \\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")

    te, va = pd.read_csv(TAB / "test_metrics.csv"), pd.read_csv(TAB / "val_metrics.csv")
    main = ["D4_cartelnet", "E1_cartelnet_lgbm", "D3_firm_gnn", "D1_mlp", "D2_bidseq_transformer", "B5_lightgbm",
            "B4_random_forest", "B1_logreg", "B0_activity_lr", "B2_naive_bayes", "B3_redflag"]
    (R / "tab_results.tex").write_text(results_table(
        te, f"Locked test origin 2024-12-31 ({te_pop['population']:,} firms, {te_pop['positives']} later sanctioned, "
            f"base rate {te_pop['base_rate'] * 100:.2f}\\%). CI: 2,000-draw bootstrap clustered by cartel. "
            "Lift = PR-AUC / base rate. R@x\\% = recall when screening the top x\\% of firms.", "tab:results", main))
    (R / "tab_results_full.tex").write_text(results_table(te.sort_values("pr_auc", ascending=False),
                                                          "All models and ablations on the locked test origin.", "tab:full"))
    (R / "tab_results_val.tex").write_text(results_table(va.sort_values("pr_auc", ascending=False),
                                                         "All models on the validation origin 2022-12-31 (used for selection).",
                                                         "tab:val"))
    print("report tables written")


if __name__ == "__main__":
    run()
