"""Collect the VM outputs (results_vm/) into results.json (headline numbers, no identifiers)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results_vm"
res = json.load(open(R / "head" / "head_results.json"))
sel = {p.stem.replace("select_", ""): json.load(open(p)) for p in R.glob("select_*.json")}
chosen = json.load(open(R / "chosen.json"))
runs = {}
for d in sorted((R / "runs").glob("*")):
    rows = [json.loads(l) for l in open(d / "train_log.jsonl")]
    runs[d.name] = {"args": {k: rows[0].get(k) for k in ("M", "K", "B", "lr", "epochs", "sup")},
                    "val_link_ap_2022": [r["val_link_ap_2022"] for r in rows if "val_link_ap_2022" in r],
                    "firm_val_ap_by_epoch": [r["val_ap_mean"] for r in sel.get(d.name, [])]}
T = res["test"]


def row(k):
    m = T[k]
    return {"pr_auc": m["pr_auc"], "pr_auc_ci": m["pr_auc_ci"], "roc_auc": m["roc_auc"], "p@100": m["p@100"],
            "p@250": m["p@250"], "p@250_ci": m["p@250_ci"], "recall@1%": m["recall@1%"],
            "recall@5%": m["recall@5%"], "lift_pr_auc": m["lift_pr_auc"]}


out = {
    "experiment": "E3 temporal graph network (TGN/TGAT-style) over the co-bid event stream",
    "selected_tgn_config": chosen["tag"], "selected_tgn_epoch": chosen["epoch"],
    "selection_rule": "max mean validation PR-AUC (3 head seeds) of the stream-only head over all configs x epochs",
    "test_population": {"n": T["tgn"]["n"], "positives": T["tgn"]["positives"], "base_rate": T["tgn"]["base_rate"]},
    "test": {k: row(k) for k in T},
    "validation_2022": {k: {"pr_auc": res[k]["val"]["pr_auc"], "roc_auc": res[k]["val"]["roc_auc"]}
                        for k in ("tgn", "tgn_tab", "tab")},
    "head_hparams": {k: {"hp": res[k]["hp"], "epochs": res[k]["best_epoch"]} for k in ("tgn", "tgn_tab", "tab")},
    "paired_delta_pr_auc_test": res["paired"],
    "tgn_runs": runs,
    "bootstrap": "2000 cluster draws (co-defendant components), seed 20261119, capstone metrics.draws",
}
json.dump(out, open(HERE / "results.json", "w"), indent=1, default=float)
print(json.dumps({k: (v["pr_auc"], v["pr_auc_ci"]) for k, v in out["test"].items()}, indent=1))
for p in res["paired"]:
    print(p["a"], "-", p["b"], round(p["delta_pr_auc"], 4), [round(x, 4) for x in p["ci"]], p["p_one_sided"])
