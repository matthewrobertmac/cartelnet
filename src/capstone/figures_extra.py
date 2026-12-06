"""
Figures F37-F40 and report/drivers.tex: why firms rank high (size, geography) and the Network Lab's collusion patterns.
Reads the same files the web app uses (webapp/insights.json, webapp/lab_public.json, webapp/ukraine.json), so every number
in the report matches the app. Run: python -m capstone.figures_extra
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

from .common import FIG, ROOT
from .figures import AQUA, BLUE, DIVERGING, INK, INK2, LIGHTGREY, MODEL_COLOR, MUTED, ORANGE, LABEL, save, subtitle

W = ROOT / "webapp"
I = json.loads((W / "insights.json").read_text())
LAB = json.loads((W / "lab_public.json").read_text())["backtest"]
GEO = json.loads((W / "ukraine.json").read_text())
base = I["base_rate"]

PAT = {"next": "Who's next?", "officer": "Shared officers", "contact_ring": "Shared contacts", "community": "High-risk communities",
       "file_ring": "Identical-file rings", "phantom": "Phantom bidders", "rotation": "Bid rotation", "cover": "Cover bidding",
       "capture": "Buyer capture"}
RULE = {"rotation": r"Two firms share $\geq$6 lots; each wins $\geq$25\% and together they win $\geq$80\%.",
        "cover": r"Two firms share $\geq$8 lots; one wins $\geq$85\%, the other $\leq$5\%.",
        "phantom": r"$\geq$15 bids and no wins, with $\geq$40\% of them against the same partner.",
        "file_ring": r"Rivals that uploaded byte-identical files in the same tender and bid against each other (groups $\leq$30 firms).",
        "officer": r"Same registered head, founder or beneficiary (EDR), and the firms bid against each other; people linked to $>$8 firms dropped.",
        "contact_ring": r"Same e-mail address or phone number in their bids, and the firms bid against each other.",
        "capture": r"Wins $\geq$60\% of one buyer's competitive lots, where the buyer had $\geq$15 such lots.",
        "next": r"Not yet sanctioned, but linked by contacts, files or officers to a firm AMCU had sanctioned before the origin.",
        "community": r"Leiden communities on strong links (identity, officers, co-bidding in $\geq$6 lots); $\geq$3 firms, ranked by mean risk."}
SRC = {"rotation": r"OECD \cite{oecd2009bidrigging}", "cover": r"OECD \cite{oecd2009bidrigging}", "phantom": r"OECD \cite{oecd2009bidrigging}",
       "file_ring": "AMCU case practice", "officer": "AMCU case practice", "contact_ring": "AMCU case practice",
       "capture": "network screen", "next": "network screen", "community": r"network screen \cite{traag2019leiden}"}


def pattern_hits():
    nodes, bp, out = LAB["nodes"], LAB.get("base_pop") or base, []
    for k in PAT:
        ms = {i for inst in LAB["patterns"].get(k, []) for i in inst["m"]}
        firms = [nodes[i] for i in ms if nodes[i]["k"] == "s" and not nodes[i].get("sb")]
        h = sum(1 for n in firms if n.get("sa")) / len(firms) if firms else 0.0
        out.append((k, h, len(firms), h / bp))
    return out, bp


def lab_dec(d):
    return f"{d['bids_min']}+" if d["bids_max"] >= 1000 else (f"{d['bids_min']}" if d["bids_min"] == d["bids_max"] else f"{d['bids_min']}–{d['bids_max']}")


def f37_size():
    Z = I["size"]
    x = np.arange(len(Z))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"wspace": 0.28})
    a1.bar(x, [d["rate"] * 100 for d in Z], color=BLUE, width=0.62)
    a1.axhline(base * 100, color=MUTED, ls="--", lw=1)
    a1.text(-0.4, base * 100 + 0.12, f"all firms {base:.1%}", color=INK2, fontsize=9)
    for i, d in enumerate(Z):
        a1.text(i, d["rate"] * 100 + 0.1, f"{d['rate']:.1%}", ha="center", fontsize=8.5, color=INK2)
    a1.set_xticks(x, [lab_dec(d) for d in Z], rotation=0, fontsize=8.5)
    a1.set_xlabel("bids in the previous three years (size decile)")
    a1.set_ylabel("% sanctioned 2025–26")
    a1.set_title("Bigger firms really are sanctioned more often")
    subtitle(a1, "Locked test: 40,798 suppliers ranked at 31 Dec 2024")
    w = 0.38
    a2.bar(x - w / 2, [d["share_of_flags_top1"] * 100 for d in Z], w, color=ORANGE, label="share of LightGBM top-1% flags")
    a2.bar(x + w / 2, [d["share_of_positives"] * 100 for d in Z], w, color=BLUE, label="share of real cases")
    a2.set_xticks(x, [lab_dec(d) for d in Z], fontsize=8.5)
    a2.set_xlabel("bids in the previous three years (size decile)")
    a2.set_ylabel("% of all flags / cases")
    a2.legend(loc="upper left")
    t = Z[-1]
    a2.text(len(Z) - 1 - w / 2, t["share_of_flags_top1"] * 100 + 1.5, f"{t['share_of_flags_top1']:.0%}", ha="center", color=INK, fontweight="bold")
    a2.set_title("…but the top-1% list leans much harder on size")
    subtitle(a2, "Where the 408 top-1% flags come from vs the 911 real cases")
    save(fig, "F37_size_vs_flags")


def f38_within_size():
    Z = I["size"]
    x = np.arange(len(Z))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for m in ["B5_lightgbm", "D3_firm_gnn", "D4_cartelnet", "B1_logreg"]:
        ys = [d["lift"].get(m) for d in Z]
        ax.plot(x, ys, marker="o", ms=4, color=MODEL_COLOR[m], lw=2.2 if m == "B5_lightgbm" else 1.4, label=LABEL[m])
    ax.axhline(1, color=MUTED, ls="--", lw=1)
    ax.text(0, 1.12, "1× = random within the band", color=INK2, fontsize=9)
    ax.set_xticks(x, [lab_dec(d) for d in Z], fontsize=8.5)
    ax.set_xlabel("bids in the previous three years (size decile)")
    ax.set_ylabel("PR-AUC ÷ band base rate")
    ax.set_ylim(0, None)
    ax.legend(ncol=2, loc="upper right")
    ax.set_title("Inside each size band, the models still rank")
    S = I["size_summary"]
    subtitle(ax, f"Size alone: PR-AUC {S['ap_size_only']:.3f} ({S['ap_size_only']/base:.1f}×); ranking within size bands: {S['ap_within_size']:.3f} ({S['ap_within_size']/base:.1f}×); LightGBM {S['ap_model']:.3f}")
    save(fig, "F38_within_size_lift")


def f39_map():
    reg = {r["key"]: r for r in I["regions"]}
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    patches, vals, keys = [], [], []
    for f in GEO["features"]:
        k = f["properties"]["key"]
        polys = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
        for poly in polys:
            ring = np.array(poly[0])
            ring[:, 0] = ring[:, 0] * np.cos(np.radians(48.5))
            patches.append(Polygon(ring, closed=True))
            vals.append(np.log2(reg[k]["oe"]) if k in reg and reg[k]["oe"] else np.nan)
            keys.append(k)
    pc = PatchCollection(patches, cmap=DIVERGING, edgecolor="white", linewidth=0.6)
    v = np.array(vals, dtype=float)
    pc.set_array(np.ma.masked_invalid(v))
    pc.set_clim(-1.2, 1.2)
    pc.cmap.set_bad("#eceae4")
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)
    for f in GEO["features"]:
        k = f["properties"]["key"]
        if k not in reg or k == "Kyiv":
            continue
        polys = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
        ring = np.array(max(polys, key=lambda p: len(p[0]))[0])
        cx, cy = ring[:, 0].mean() * np.cos(np.radians(48.5)), ring[:, 1].mean()
        ax.text(cx, cy, f"{I['labels'][k]}\n{reg[k]['oe']:.2f}×", ha="center", va="center", fontsize=7, color=INK)
    cb = fig.colorbar(pc, ax=ax, shrink=0.55, pad=0.01)
    cb.set_ticks(np.log2([0.5, 0.75, 1, 1.5, 2]))
    cb.set_ticklabels(["0.5×", "0.75×", "1×", "1.5×", "2×"])
    cb.set_label("sanctioned cases ÷ expected from firm sizes")
    G = I["geo_summary"]
    ax.set_title("Geography adds little once firm size is accounted for", loc="left")
    ax.text(0, 1.0, f"Oblast of registration · even knowing each oblast's true 2025–26 rate ranks firms at only {G['ap_region_oracle']/base:.1f}× random · "
            "Crimea and Sevastopol: no data", transform=ax.transAxes, fontsize=9, color=INK2)
    save(fig, "F39_oblast_map")


def f40_patterns():
    hits, bp = pattern_hits()
    hits = sorted(hits, key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    y = np.arange(len(hits))
    cols = [AQUA if r[3] >= 3 else (BLUE if r[3] >= 1.5 else LIGHTGREY) for r in hits]
    ax.barh(y, [r[1] * 100 for r in hits], color=cols, height=0.6)
    ax.axvline(bp * 100, color=MUTED, ls="--", lw=1)
    ax.text(bp * 100 + 0.3, len(hits) - 0.4, f"all screened firms {bp:.1%}", fontsize=9, color=INK2)
    for i, r in enumerate(hits):
        ax.text(r[1] * 100 + 0.4, i, f"{r[1]:.1%} · {r[3]:.1f}×  (n={r[2]})", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [PAT[r[0]] for r in hits])
    ax.set_xlabel("% of the pattern's firms sanctioned by AMCU in 2025–26 (backtest)")
    ax.set_xlim(0, max(r[1] for r in hits) * 100 * 1.45)
    ax.set_title("Which collusion patterns preceded real sanctions?")
    subtitle(ax, "Network Lab rules applied to bids up to 31 Dec 2024; firms already sanctioned by then excluded")
    save(fig, "F40_pattern_hit_rates")
    return hits, bp


def write_tex(hits, bp):
    S, G, Z = I["size_summary"], I["geo_summary"], I["size"]
    R = [r for r in I["regions"] if r["firms"] >= 500]
    hi, lo = max(R, key=lambda r: r["oe"]), min(R, key=lambda r: r["oe"])
    hd = {k: (h, n, l) for k, h, n, l in hits}
    rows = "\n".join(rf"{PAT[k]} & {RULE[k]} & {SRC[k]} & {hd[k][0]:.1%} & {hd[k][2]:.1f}$\times$ \\"
                     for k in sorted(PAT, key=lambda k: -hd[k][0]))
    tex = rf"""% generated by python -m capstone.figures_extra (numbers from webapp/insights.json and webapp/lab_public.json)
\section{{Why firms rank high: size, geography and collusion patterns}}\label{{sec:drivers}}
A natural objection to any risk ranking is that it simply flags the largest, busiest suppliers. We test this directly on the locked test
(origin 31 December 2024), and then describe the rule-based collusion patterns that the web app's Network Lab uses to explain individual scores.

\subsection{{Is it just size?}}
Partly. Size is a genuine risk factor: firms in the largest size decile (73 or more bids in three years) were sanctioned at
{Z[-1]['rate']:.1%} against {Z[0]['rate']:.1%} in the smallest (Figure~\ref{{fig:F37_size_vs_flags}}), and LightGBM's percentile has a Spearman
correlation of {S['spearman_size_model']:.2f} with a firm's bid count. The short list over-weights size, however: {S['top1_from_top_size_decile']:.0%}
of LightGBM's top-1\% flags fall in the largest decile, which produced only {S['pos_from_top_size_decile']:.0%} of real cases. Size alone
is a weak ranking (PR-AUC {S['ap_size_only']:.3f}, {S['ap_size_only']/base:.1f}$\times$ random) next to LightGBM ({S['ap_model']:.3f},
{S['ap_model']/base:.1f}$\times$). Ranking firms only against others of the same size decile still reaches PR-AUC {S['ap_within_size']:.3f}
({S['ap_within_size']/base:.1f}$\times$), and every model beats random inside every size band (Figure~\ref{{fig:F38_within_size_lift}}).
Network position, shared contacts and identical documents therefore carry signal that size does not.
\fig{{F37_size_vs_flags}}{{Sanction rate by size decile (left) and where LightGBM's top-1\% flags come from compared with real cases (right).}}
\fig[0.8]{{F38_within_size_lift}}{{PR-AUC lift within each size decile. Values above 1$\times$ mean the model separates firms of the same size.}}

\subsection{{Does geography matter?}}
Very little. Scoring every firm by its oblast's \emph{{actual}} 2025--26 sanction rate, an optimistic in-sample oracle, ranks firms at only
{G['ap_region_oracle']/base:.1f}$\times$ random (PR-AUC {G['ap_region_oracle']:.3f}); adding size to that oracle reaches {G['ap_size_region_oracle']:.3f}, still
well below LightGBM. After adjusting for each oblast's mix of firm sizes, most oblasts sit close to their expected number of cases
(Figure~\ref{{fig:F39_oblast_map}}). Among oblasts with at least 500 suppliers the highest ratio is {hi['label']} ({hi['oe']:.2f}$\times$) and the lowest is
{lo['label']} ({lo['oe']:.2f}$\times$), differences small enough to reflect regional enforcement rather than regional collusion. The web app's map adds
supplier-to-buyer flows between oblasts and cross-oblast links between high-risk rivals.
\fig[0.85]{{F39_oblast_map}}{{Observed sanctioned cases divided by the number expected from each oblast's firm-size mix (locked test).}}

\subsection{{Collusion patterns}}
To make individual scores interpretable, the Network Lab applies nine fixed rules to the three years of bids before the origin
(Table~\ref{{tab:patterns}}). Three translate the classic schemes in the OECD guidelines \cite{{oecd2009bidrigging}} (bid rotation, cover
bidding and complementary ``phantom'' bids); three encode the evidence AMCU decisions typically rely on (shared contacts, identical bid files,
linked officers, the last from the Unified State Register); three are network screens. Thresholds were set by hand, not tuned, and the rules play no
part in model training. The backtest is their only validation (Figure~\ref{{fig:F40_pattern_hit_rates}}). Links to firms already sanctioned (``Who's next?'',
{hd['next'][2]:.1f}$\times$ the {bp:.1%} base rate), shared officers ({hd['officer'][2]:.1f}$\times$) and shared contacts ({hd['contact_ring'][2]:.1f}$\times$) clearly preceded
real sanctions, while the textbook rotation ({hd['rotation'][2]:.1f}$\times$) and cover-bidding ({hd['cover'][2]:.1f}$\times$) signatures barely did and buyer capture caught
none. This mirrors the model results: on Prozorro, \emph{{who is connected to whom}} predicts enforcement better than bid-price or win-pattern
screens. ``Who's next?'' partly reflects association with known cartels, so it is a lead for investigators, not independent evidence.
\begin{{table}}[H]\centering\small
\caption{{Network Lab collusion patterns, their rules and backtest hit rates (share of the pattern's not-yet-sanctioned firms sanctioned in 2025--26).}}\label{{tab:patterns}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{2.5cm}}>{{\raggedright\arraybackslash}}p{{7.3cm}}>{{\raggedright\arraybackslash}}p{{2.4cm}}rr@{{}}}}
\toprule
Pattern & Rule & Source & Hit rate & vs all \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{table}}
\fig[0.82]{{F40_pattern_hit_rates}}{{Backtest hit rate of each Network Lab pattern against the base rate of all screened firms.}}
"""
    import re
    head, body = tex.split("\n", 1)
    body = re.sub(r"(?<!\\)%", r"\\%", body)           # escape every unescaped percent sign in generated numbers
    tex = head + "\n" + body
    (ROOT / "report" / "drivers.tex").write_text(tex)
    print("wrote report/drivers.tex")


def write_keyfacts():
    D = json.loads((W / "data.json").read_text())
    T = {r["model"]: r for r in D["test"]}
    best = max(D["test"], key=lambda r: r["pr_auc"])
    ab = next(r for r in D["audit_budget"] if r["model"] == best["model"] and abs(r["budget_share"] - 0.01) < 1e-9)
    P = {(r["a"], r["b"]): r for r in D["paired"] if r["metric"] == "pr_auc"}
    g, c = P[("D3_firm_gnn", "D1_mlp")], P[("D4_cartelnet", "B1_logreg")]
    mac = {"KBestModel": "LightGBM" if best["model"] == "B5_lightgbm" else best["label"], "KBestAP": f"{best['pr_auc']:.3f}",
           "KBestLift": f"{best['lift_pr_auc']:.1f}", "KTopHits": str(ab["hits"]), "KTopAudits": str(ab["audits"]),
           "KTopRandom": f"{ab['random_hits']:.0f}", "KTopMult": f"{ab['hits'] / ab['random_hits']:.1f}",
           "KGnnAP": f"{T['D3_firm_gnn']['pr_auc']:.3f}", "KGnnDelta": f"{g['delta']:+.3f}", "KGnnP": f"{g['p_holm']:.3f}",
           "KCnDelta": f"{c['delta']:+.3f}", "KCnAP": f"{T['D4_cartelnet']['pr_auc']:.3f}", "KLrAP": f"{T['B1_logreg']['pr_auc']:.3f}",
           "KSizeShare": f"{I['size_summary']['top1_from_top_size_decile']:.0%}".replace("%", r"\%"),
           "KWithinSize": f"{I['size_summary']['ap_within_size'] / base:.1f}"}
    (ROOT / "report" / "keyfacts.tex").write_text("% generated by python -m capstone.figures_extra\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote report/keyfacts.tex")


def run():
    f37_size()
    f38_within_size()
    f39_map()
    hits, bp = f40_patterns()
    write_tex(hits, bp)
    write_keyfacts()


if __name__ == "__main__":
    run()
