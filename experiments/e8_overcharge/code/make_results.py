"""Assemble results.json and a markdown results table from analysis outputs. Usage: make_results.py <work> <expdir>"""
import json
import sys

work, exp = sys.argv[1:3]
A = json.load(open(f"{work}/analysis.json"))
try:
    X = json.load(open(f"{work}/ex/analysis.json"))
except FileNotFoundError:
    X = None
TR = json.load(open(f"{work}/train_report_all.json"))
pct = lambda b: round((2.718281828459045 ** b - 1) * 100, 2)


def ci(r):
    return {"pct": pct(r["beta"]), "lo": pct(r["lo"]), "hi": pct(r["hi"]), "n_lots": r.get("n_treated")}


out = {"experiment": "E8 overcharge regression", "oos_lots": A["n_oos_lots"], "oos_buyers": A["n_oos_buyers"],
       "oos_period_observed": A["oos_period"], "coverage_scored_winner": A["coverage"]["D4_cartelnet"]["share"],
       "bootstrap_draws_buyer_clustered": A["bootstrap"],
       "fair_models": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in A["fair_diag"].items()},
       "fair_models_fit": {"n_dev_2016_2023": TR["n_dev"], "n_holdout_2024": TR["n_hold2024"], "n_refit_2016_2024": TR["n_full"],
                           "mlp_best_epoch": {k: TR["models"][k]["best_epoch"] for k in ["mlp_nocomp", "mlp_comp"]},
                           "lgb_best_iter": {k: TR["models"][k]["best_iter"] for k in ["lgb_nocomp", "lgb_comp"]}},
       "headline": {}, "all_estimates_pct": {}, "mechanism": {}, "uah": {}, "robustness": {}}
for s in ["D4_cartelnet", "B5_lightgbm", "B1_logreg"]:
    for g in ["top1", "top5", "top10"]:
        for c in ["mlp_nocomp", "mlp_comp", "lgb_nocomp", "lgb_comp"]:
            for sp in ["raw", "cell", "buyer", "both"]:
                out["all_estimates_pct"][f"{s}|{g}|{c}|{sp}"] = ci(A["estimates"][f"{s}|{g}|premium_{c}|{sp}"])
        for sp in ["raw", "cell", "buyer", "both"]:
            out["all_estimates_pct"][f"{s}|{g}|raw_log_ratio_no_model|{sp}"] = ci(A["estimates"][f"{s}|{g}|raw_log_ratio|{sp}"])
for g in ["top1", "top5"]:
    for c in ["mlp_nocomp", "mlp_comp"]:
        out["headline"][f"D4_cartelnet|{g}|{c}|buyer+cell FE"] = ci(A["estimates"][f"D4_cartelnet|{g}|premium_{c}|both"])
        out["robustness"][f"contested_lots_only(n_priced>=2)|D4|{g}|{c}"] = ci(A["estimates"][f"D4_cartelnet|{g}|premium_{c}|both|contested_only"])
        if X:
            out["robustness"][f"fair_model_fit_excluding_D4_top5_winners|D4|{g}|{c}"] = ci(X["estimates"][f"D4_cartelnet|{g}|premium_{c}|both"])
out["mechanism"] = {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in A["mechanism"].items()}
out["uah"] = {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in A["uah"].items()}
out["deciles_D4_mlp_nocomp_both_pct"] = [{"group": r["group"], "n": r["n"], "pct": pct(r["mean"]), "lo": pct(r["lo"]),
                                          "hi": pct(r["hi"])} for r in A["deciles"]["D4_cartelnet|mlp_nocomp"] if r["spec"] == "both"]
out["deciles_D4_mlp_comp_both_pct"] = [{"group": r["group"], "n": r["n"], "pct": pct(r["mean"]), "lo": pct(r["lo"]),
                                        "hi": pct(r["hi"])} for r in A["deciles"]["D4_cartelnet|mlp_comp"] if r["spec"] == "both"]
json.dump(out, open(f"{exp}/results.json", "w"), indent=1)

# markdown table for the README
f = lambda r: f"{r['pct']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
lines = ["| scorer | group | lots | raw diff, no comp. | buyer+cell FE, no comp. | raw diff, bidders fixed | buyer+cell FE, bidders fixed | LightGBM fair price, buyer+cell FE, no comp. |",
         "|---|---|---|---|---|---|---|---|"]
for s, n in [("D4_cartelnet", "CartelNet D4"), ("B5_lightgbm", "LightGBM B5"), ("B1_logreg", "LogReg B1")]:
    for g in ["top1", "top5", "top10"]:
        E = out["all_estimates_pct"]
        lines.append(f"| {n} | {g.replace('top', 'top ')}% | {E[f'{s}|{g}|mlp_nocomp|raw']['n_lots']:,} | "
                     f"{f(E[f'{s}|{g}|mlp_nocomp|raw'])} | {f(E[f'{s}|{g}|mlp_nocomp|both'])} | {f(E[f'{s}|{g}|mlp_comp|raw'])} | "
                     f"{f(E[f'{s}|{g}|mlp_comp|both'])} | {f(E[f'{s}|{g}|lgb_nocomp|both'])} |")
open(f"{work}/table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(json.dumps(out["robustness"], indent=1))
