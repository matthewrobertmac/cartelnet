"""
Stage `figures`: every chart for the report, the slides and the web app (PNG 220 dpi + PDF).

Design rules (consistent across all figures): one colour per entity, fixed everywhere (CartelNet is
always blue, LightGBM orange, logistic regression aqua ...); thin marks, recessive grid, direct labels
where few series; no dual axes; diverging maps use blue <-> red with a grey midpoint.
"""
from __future__ import annotations

import json
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .common import FIG, LOGS, TAB, read_metrics

# ── palette (validated reference palette, light surface) ──
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8985", "#e6e5e0"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                           "#008300", "#6250d6", "#e34948")
LIGHTGREY = "#c9c8c2"
MODEL_COLOR = {"D4_cartelnet": BLUE, "B5_lightgbm": ORANGE, "B1_logreg": AQUA, "D1_mlp": VIOLET,
               "D2_bidseq_transformer": MAGENTA, "D3_firm_gnn": YELLOW, "B0_activity_lr": MUTED,
               "E1_cartelnet_lgbm": GREEN, "A1_cartelnet_no_identity": "#86b6ef", "A2_cartelnet_no_graph": "#1c5cab"}
KIND_COLOR = {"Benchmark": MUTED, "Deep learning": BLUE, "Ablation": "#86b6ef", "Ensemble": GREEN}
FAMILY_COLOR = {"Activity / size": BLUE, "Price screens": ORANGE, "Award outcomes": AQUA, "Identity links": YELLOW,
                "Graph statistics": MAGENTA}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a2a1", "#c23434"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.family": ["Helvetica Neue", "DejaVu Sans"],
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10.5,
    "axes.edgecolor": LIGHTGREY, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 26, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.frameon": False,
    "legend.fontsize": 9.5, "lines.linewidth": 2.0, "figure.dpi": 110})

LABEL = {"B0_activity_lr": "Activity-only LR", "B1_logreg": "Logistic regression", "B2_naive_bayes": "Naive Bayes",
         "B3_redflag": "Red-flag index", "B4_random_forest": "Random forest", "B5_lightgbm": "LightGBM",
         "B6_lightgbm_no_identity": "LightGBM − identity", "D1_mlp": "MLP", "D2_bidseq_transformer": "BidSeq Transformer",
         "D3_firm_gnn": "Firm GNN", "D4_cartelnet": "CartelNet", "A1_cartelnet_no_identity": "CartelNet − identity",
         "A2_cartelnet_no_graph": "CartelNet − graph", "E1_cartelnet_lgbm": "CartelNet + LightGBM"}
DONE: list[str] = []


def subtitle(ax, text):
    ax.text(0, 1.018, text, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    DONE.append(name)


def t(name):
    return pd.read_csv(TAB / name)


def color(m):
    return MODEL_COLOR.get(m, LIGHTGREY)


# ═══════════════════════════ EDA ═══════════════════════════
def f01_volume():
    d = t("eda_volume.csv")
    d = d[(d.year >= 2016) & (d.year <= 2026)]
    p = d.pivot_table(index="year", columns="procedure", values="bids", aggfunc="sum").fillna(0) / 1e6
    order = ["Below threshold", "Price quotation", "Open above threshold", "Other competitive"]
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bottom = np.zeros(len(p))
    for o, c in zip(order, cols):
        if o in p:
            ax.bar(p.index, p[o], bottom=bottom, color=c, width=0.72, label=o, edgecolor=SURF, linewidth=1.5)
            bottom += p[o].to_numpy()
    for x, v in zip(p.index, bottom):
        ax.text(x, v + 0.02, f"{v:.2f}M", ha="center", fontsize=8.5, color=INK2)
    ax.axvspan(2021.6, 2022.4, color="#f0efec", zorder=0)
    ax.text(2022, bottom.max() * 1.05, "Full-scale\ninvasion", ha="center", fontsize=8.5, color=INK2)
    ax.set_ylabel("Bids (millions)")
    ax.set_xticks(p.index)
    ax.set_title("8.2 million competitive bids, 2016 – Sept 2026")
    subtitle(ax, "Prozorro bids in competitive procedures by year of the tender deadline (2026 is partial)")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.1))
    ax.set_ylim(0, bottom.max() * 1.18)
    save(fig, "F01_data_volume")


def f02_labels_timeline():
    d = t("eda_decisions_by_year_office.csv").groupby("year").agg(firms=("firms", "sum"), decisions=("decisions", "sum"))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(d.index, d.firms, color=BLUE, width=0.7)
    for x, v in zip(d.index, d.firms):
        ax.text(x, v + 15, f"{v:,}", ha="center", fontsize=8.5, color=INK2)
    for a, b, c in ((2018.55, 2022.45, "#cde2fb"), (2022.55, 2024.45, "#fde2d2"), (2024.55, 2026.45, "#d3f1e5")):
        ax.axvspan(a, b, color=c, zorder=0, alpha=0.8)
    ax.text(2020.5, d.firms.max() * 1.12, "train label windows\n(2019–2022)", ha="center", fontsize=8.5, color=INK2)
    ax.text(2023.5, d.firms.max() * 1.12, "validation\n(2023–24)", ha="center", fontsize=8.5, color=INK2)
    ax.text(2025.5, d.firms.max() * 1.12, "locked test\n(2025–Sep 26)", ha="center", fontsize=8.5, color=INK2)
    ax.set_ylim(0, d.firms.max() * 1.3)
    ax.set_ylabel("Firm × decision records")
    ax.set_xticks(d.index)
    ax.set_title("The ground truth: AMCU bid-rigging decisions")
    subtitle(ax, "Firms named in Antimonopoly Committee bid-rigging decisions, by decision year (de-duplicated register)")
    save(fig, "F02_label_timeline")


def f03_split_design():
    pops = t("eda_populations.csv")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.grid(False)
    rolec = {"train": BLUE, "final-fit only": "#86b6ef", "validation": ORANGE, "test": AQUA}
    for i, r in enumerate(pops.itertuples()):
        T = pd.Timestamp(r.origin)
        y = len(pops) - i
        lo = T - pd.DateOffset(years=3)
        E = pd.Timestamp(r.label_end)
        ax.barh(y, (T - lo).days / 365.25, left=lo.year + lo.dayofyear / 365.25, height=0.5, color="#e6e5e0")
        ax.barh(y, (E - T).days / 365.25, left=T.year + T.dayofyear / 365.25, height=0.5, color=rolec[r.role])
        ax.text(lo.year + lo.dayofyear / 365.25 + 0.12, y, "features (3-year window)", va="center", fontsize=8, color=INK2)
        ax.text(E.year + E.dayofyear / 365.25 + 0.08, y,
                f"{r.role}: {r.population:,} firms · {r.positives:,} positives ({r.base_rate:.1%})", va="center",
                fontsize=8.5, color=INK)
        ax.plot([T.year + 1], [y], marker="|", color=INK, ms=14)
    ax.set_yticks(range(len(pops), 0, -1), [o[:4] + " origin" for o in pops.origin])
    ax.set_xlim(2015.9, 2031.5)
    ax.set_xticks(range(2016, 2027))
    ax.spines["left"].set_visible(False)
    ax.set_title("Temporal split: learn from the past, predict future sanctions")
    subtitle(ax, "Grey = data the model sees; colour = label window (first AMCU decision after the origin)")
    save(fig, "F03_split_design")


def f04_imbalance():
    p = t("eda_populations.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    c = [{"train": BLUE, "final-fit only": "#86b6ef", "validation": ORANGE, "test": AQUA}[r] for r in p.role]
    ax.bar(p.origin.str[:4], p.base_rate * 100, color=c, width=0.6)
    for i, r in enumerate(p.itertuples()):
        ax.text(i, r.base_rate * 100 + 0.05, f"{r.base_rate:.2%}\n1 in {1 / r.base_rate:.0f}", ha="center", fontsize=8.5, color=INK)
    ax.set_ylabel("Share later sanctioned (%)")
    ax.set_ylim(0, p.base_rate.max() * 100 * 1.35)
    ax.set_title("Severe class imbalance: 0.7–2.2% positives")
    subtitle(ax, "Base rate of the target per origin (blue train · light blue final-fit · orange validation · aqua test)")
    save(fig, "F04_class_imbalance")


def f05_timing_artefact():
    d = t("eda_timing_artefact.csv")
    d = d[(d.year >= 2016) & (d.year <= 2026)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(d.year, d.share_within_10min * 100, color=RED, marker="o", ms=6)
    ax.axvline(2022.5, color=MUTED, lw=1, ls="--")
    ax.text(2022.6, d.share_within_10min.max() * 90, "timestamp semantics change", fontsize=8.5, color=INK2)
    ax.set_ylabel("Bids ≤ 10 min after a rival (%)")
    ax.set_ylim(0, None)
    ax.set_title("Data-quality fix: timing screens were an artefact")
    subtitle(ax, "Before 2023 the bid 'date' is a last-modified time, so 'submitted close together' is not observable → dropped")
    save(fig, "F05_timing_artefact")


def f06_univariate():
    d = t("eda_feature_profile.csv")
    d["dev"] = d.univariate_auc - 0.5
    d = d.reindex(d.dev.abs().sort_values(ascending=False).index).head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.hlines(range(len(d)), 0.5, d.univariate_auc, color=[FAMILY_COLOR[f] for f in d.family], lw=2)
    ax.scatter(d.univariate_auc, range(len(d)), color=[FAMILY_COLOR[f] for f in d.family], s=40, zorder=3,
               edgecolor=SURF, linewidth=1.5)
    ax.set_yticks(range(len(d)), d.feature)
    ax.axvline(0.5, color=MUTED, lw=1)
    ax.set_xlabel("Univariate ROC-AUC on the training panel (0.5 = no signal)")
    ax.legend(handles=[mpatches.Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], loc="lower right")
    ax.set_title("Which single features separate future cartelists?")
    subtitle(ax, "25 strongest features; network position and activity lead; below 0.5 = lower among later-sanctioned firms")
    save(fig, "F06_univariate_auc")


def f07_distributions():
    s = pd.read_parquet(TAB / "eda_sample_train.parquet")
    feats = [("n_bids", "Bids in window", True), ("win_rate", "Win rate", False),
             ("share_close_loser", "Share of close losing bids", False), ("n_identity_links", "Identity-linked firms", True),
             ("top_partner_share", "Share of bids with top partner", False), ("mean_lot_cv", "Mean bid CV in lots", False)]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (f, lab, logx) in zip(axs.flat, feats):
        for y, c, name in ((0, MUTED, "not sanctioned"), (1, BLUE, "later sanctioned")):
            v = s.loc[s.y == y, f].dropna().to_numpy()
            if logx:
                v = np.log10(1 + v)
            v = np.sort(v)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, label=name, lw=2)
        ax.set_title(lab, fontsize=10.5)
        ax.set_xlabel("log10(1 + x)" if logx else "", fontsize=9)
        ax.set_ylim(0, 1)
    axs[0, 0].set_ylabel("Cumulative share of firms")
    axs[1, 0].set_ylabel("Cumulative share of firms")
    axs[0, 0].legend(loc="lower right")
    fig.suptitle("Later-sanctioned firms are bigger, more connected, and lose more often by a hair", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK, y=1.02)
    fig.text(0.01, 0.955, "Empirical CDFs on the training panel (2018–2020 origins); blue curve shifted right = higher values",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "F07_feature_distributions")


def f08_corr():
    c = pd.read_csv(TAB / "eda_feature_corr.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.grid(False)
    im = ax.imshow(c.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(c)), c.index, fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.set_label("Spearman ρ")
    ax.set_title("Feature correlations (training panel)")
    subtitle(ax, "Activity counts form one correlated block; identity and price screens are largely distinct")
    save(fig, "F08_feature_correlation")


def f09_missing():
    d = t("eda_feature_profile.csv")
    d = d[d.missing > 0.001].sort_values("missing")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(d) + 1)))
    ax.barh(d.feature, d.missing * 100, color=[FAMILY_COLOR[f] for f in d.family], height=0.6)
    for i, v in enumerate(d.missing):
        ax.text(v * 100 + 0.5, i, f"{v:.0%}", va="center", fontsize=8.5, color=INK2)
    ax.set_xlabel("Missing (%) — imputed with the training median + a missing-indicator column")
    ax.set_title("Missing values are structural, not random")
    subtitle(ax, "e.g. relative distance needs ≥ 3 priced bids; partner screens need a partner seen ≥ 3 times")
    save(fig, "F09_missingness")


def f10_identity():
    d = t("eda_identity_by_label.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(d.origin.nunique())
    for j, (y, c, lab) in enumerate(((0, MUTED, "not sanctioned"), (1, BLUE, "later sanctioned"))):
        v = d[d.y == y].sort_values("origin")
        ax.bar(x + (j - 0.5) * 0.36, v.any_identity_link * 100, width=0.34, color=c, label=lab)
        for xi, vv in zip(x, v.any_identity_link):
            ax.text(xi + (j - 0.5) * 0.36, vv * 100 + 1, f"{vv:.0%}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, sorted(d.origin.str[:4].unique()))
    ax.set_ylabel("Firms with ≥ 1 identity link (%)")
    ax.legend(loc="upper left")
    ax.set_title("Identity evidence is more common among future cartelists")
    subtitle(ax, "Share of firms sharing an e-mail, phone, contact person, address or identical bid file with another firm, at T")
    save(fig, "F10_identity_prevalence")


def f11_degrees():
    g = pd.read_parquet(TAB / "eda_graph_val.parquet")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col, lab in ((axs[0], "cobid_degree", "Co-bidding degree"), (axs[1], "ident_degree", "Identity-link degree")):
        for y, c, name in ((0, MUTED, "not sanctioned"), (1, BLUE, "later sanctioned")):
            v = g.loc[g["pop"] & (g.y == y), col].to_numpy()
            vals, cnt = np.unique(v[v > 0], return_counts=True)
            ax.loglog(vals, cnt / cnt.sum(), "o", ms=3, color=c, alpha=0.8, label=name)
        ax.set_xlabel(lab)
        ax.set_ylabel("Share of firms")
    axs[0].legend()
    axs[0].set_title("Heavy-tailed firm graphs", fontsize=11.5)
    v = g.loc[g["pop"], "seq_len"]
    axs[2].hist(v, bins=np.arange(0, 132, 4), color=BLUE, edgecolor=SURF)
    axs[2].set_xlabel("Bids in the Transformer sequence (cap 128)")
    axs[2].set_ylabel("Firms")
    axs[2].set_title(f"Sequence length (median {int(v.median())})", fontsize=11.5)
    fig.tight_layout()
    save(fig, "F11_graph_and_sequence_stats")


def f12_ego():
    import networkx as nx
    try:
        e, n = t("eda_ego_edges.csv"), t("eda_ego_nodes.csv")
    except FileNotFoundError:
        return
    G = nx.Graph()
    G.add_nodes_from(n.node)
    for r in e.itertuples():
        G.add_edge(r.u, r.v, kind=r.kind)
    if G.number_of_nodes() > 220:
        keep = set(n.node[n.role != "not sanctioned"]) | set(sorted(G.degree, key=lambda x: -x[1])[:160][i][0] for i in range(160))
        G = G.subgraph(keep).copy()
    pos = nx.spring_layout(G, seed=3, k=0.35)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.grid(False)
    ax.axis("off")
    cob = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "cob"]
    idn = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "idn"]
    nx.draw_networkx_edges(G, pos, edgelist=cob, edge_color=LIGHTGREY, width=0.6, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=idn, edge_color=RED, width=1.6, ax=ax)
    rc = {"sanctioned later (same case)": BLUE, "sanctioned later (other case)": AQUA, "sanctioned before T": ORANGE,
          "not sanctioned": "#b5b4ae"}
    roles = n.set_index("node").role
    for role, c in rc.items():
        nodes = [v for v in G if roles.get(v) == role]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=c, node_size=[40 if role == "not sanctioned" else 120] * len(nodes),
                               edgecolors=SURF, linewidths=1.2, ax=ax, label=role)
    ax.legend(handles=[mpatches.Patch(color=c, label=r) for r, c in rc.items()] +
              [plt.Line2D([], [], color=RED, lw=1.6, label="identity link (shared contact / file)"),
               plt.Line2D([], [], color=LIGHTGREY, lw=1, label="co-bid ≥ 2 lots")], loc="lower left", fontsize=8.5)
    ax.set_title("What the GNN sees: a cartel's neighbourhood at the 2022 origin")
    subtitle(ax, "Anonymised firms around one later-sanctioned multi-firm case; no firm is identified")
    save(fig, "F12_cartel_ego_network")


def f13_lot_cv():
    d = t("eda_lot_cv.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for g, c in (("Other lots", MUTED), ("Lot with a sanctioned bidder", BLUE)):
        v = d[d.grp == g].sort_values("cv_bin")
        ax.plot(v.cv_bin, v.lots / v.lots.sum() * 100, color=c, label=g)
    ax.set_xlabel("Coefficient of variation of bids in the lot (capped at 0.6)")
    ax.set_ylabel("Share of lots (%)")
    ax.legend()
    ax.set_title("Classic price screen: bids in cartel lots are only mildly tighter")
    subtitle(ax, "Imhof (2018) coefficient of variation; lots involving a firm ever sanctioned vs all other lots")
    save(fig, "F13_lot_cv_screen")


def f14_case_sizes():
    d = t("eda_case_sizes.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    lab = [str(x) if x < 6 else "6+" for x in d.firms_per_decision]
    ax.bar(lab, d.decisions, color=BLUE, width=0.6)
    for i, v in enumerate(d.decisions):
        ax.text(i, v + 10, f"{v:,}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xlabel("Firms named per decision")
    ax.set_ylabel("Decisions")
    ax.set_title("Most cartels are pairs")
    subtitle(ax, "AMCU bid-rigging decisions by number of firms named")
    save(fig, "F14_case_sizes")


# ═══════════════════════════ architecture ═══════════════════════════
def f15_architecture():
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)

    def box(x, y, w, h, text, fc, ec=None, fs=9.5, bold=False, tc=INK):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc,
                                             ec=ec or fc, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    rows = [(4.55, "#d3e5fb", "Bid sequence\nlast 128 bids · 24 numeric\n+ procedure/CPV/region tokens",
             "Token embedding\n+ recency position", "Transformer encoder\n(pre-LN, multi-head\nself-attention)",
             "Attention\npooling"),
            (2.55, "#fde2d2", "Tabular screens\n68 features: activity,\nprice, outcomes, identity, graph",
             "Signed log →\nimpute + flags →\nstandardise", "MLP encoder\n2 × (Linear·LN·GELU·\nDropout)", None),
            (0.55, "#d3f1e5", "Firm graph\n2 co-bid relations\n3 identity relations", "Node states =\nMLP encoder output",
             "Relational GCN\n5 typed relations +\nresidual + LayerNorm", None)]
    for y, c, a, b, cc, d in rows:
        box(0.1, y, 2.3, 1.2, a, c, fs=8.8)
        box(2.8, y, 1.9, 1.2, b, "#f0efec", fs=8.8)
        box(5.1, y, 2.2, 1.2, cc, c, fs=8.8, bold=True)
        arrow(2.4, y + 0.6, 2.8, y + 0.6)
        arrow(4.7, y + 0.6, 5.1, y + 0.6)
        if d:
            box(7.65, y, 1.1, 1.2, d, "#f0efec", fs=8.8)
            arrow(7.3, y + 0.6, 7.65, y + 0.6)
    arrow(6.2, 2.55, 6.2, 1.75)
    ax.text(6.3, 2.12, "node states", fontsize=8, color=INK2)
    box(9.2, 2.0, 1.25, 2.1, "Concat\n→ MLP head\n→ logit", "#e6e5e0", fs=9.5, bold=True)
    arrow(8.75, 5.15, 9.2, 3.8)
    arrow(7.3, 3.15, 9.2, 3.05)
    arrow(7.3, 1.15, 9.2, 2.3)
    box(10.75, 2.55, 1.15, 1.0, "P(future\nAMCU\nsanction)", BLUE, fs=9, bold=True, tc="white")
    arrow(10.45, 3.05, 10.75, 3.05)
    ax.text(0.1, 5.92, "CartelNet: three views of a firm, fused end-to-end", fontsize=14, fontweight="bold", color=INK)
    save(fig, "F15_architecture")


# ═══════════════════════════ training ═══════════════════════════
def f16_training_curves():
    names = [("D1_mlp", "MLP"), ("D2_bidseq_transformer", "BidSeq Transformer"), ("D3_firm_gnn", "Firm GNN"),
             ("D4_cartelnet", "CartelNet")]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6), sharex=True)
    for j, (k, lab) in enumerate(names):
        f = LOGS / f"final_hist_{k}.json"
        if not f.exists():
            continue
        hs = json.loads(f.read_text())
        for s, h in enumerate(hs):
            d = pd.DataFrame(h)
            a = 1.0 if s == 0 else 0.45
            axs[0, j].plot(d.epoch, d.train_loss, color=color(k), alpha=a, lw=1.8, label="train" if s == 0 else None)
            axs[0, j].plot(d.epoch, d.val_loss * d.train_loss.iloc[0] / d.val_loss.iloc[0], color=MUTED, alpha=a, lw=1.4, ls="--",
                           label="validation (rescaled)" if s == 0 else None)
            axs[1, j].plot(d.epoch, d.val_ap, color=color(k), alpha=a, lw=1.8)
            best = d.val_ap.idxmax()
            axs[1, j].plot(d.epoch[best], d.val_ap[best], "o", color=color(k), ms=7, mec=SURF, alpha=a)
        axs[0, j].set_title(lab, fontsize=11.5)
        axs[1, j].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Loss")
    axs[1, 0].set_ylabel("Validation PR-AUC")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Training dynamics: early stopping on validation PR-AUC (3 seeds each)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK, y=1.02)
    fig.text(0.01, 0.955, "Dots mark the epoch kept; validation loss rescaled to the first training loss for shape comparison",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "F16_training_curves")


def f16_training_curves_slide():
    """Slide version of F16: one row per model (loss | validation PR-AUC), no suptitle, larger type."""
    names = [("D1_mlp", "MLP"), ("D2_bidseq_transformer", "BidSeq Transformer"), ("D3_firm_gnn", "Firm GNN"),
             ("D4_cartelnet", "CartelNet")]
    fig, axs = plt.subplots(4, 2, figsize=(7.6, 8.6), sharex=True)
    for i, (k, lab) in enumerate(names):
        f = LOGS / f"final_hist_{k}.json"
        if not f.exists():
            continue
        for s, h in enumerate(json.loads(f.read_text())):
            d = pd.DataFrame(h)
            a = 1.0 if s == 0 else 0.4
            axs[i, 0].plot(d.epoch, d.train_loss, color=color(k), alpha=a, lw=2, label="train" if s == 0 else None)
            axs[i, 0].plot(d.epoch, d.val_loss * d.train_loss.iloc[0] / d.val_loss.iloc[0], color=MUTED, alpha=a, lw=1.6,
                           ls="--", label="validation (rescaled)" if s == 0 else None)
            axs[i, 1].plot(d.epoch, d.val_ap, color=color(k), alpha=a, lw=2)
            b = d.val_ap.idxmax()
            axs[i, 1].plot(d.epoch[b], d.val_ap[b], "o", color=color(k), ms=8, mec=SURF, alpha=a)
        axs[i, 0].set_ylabel(lab, fontsize=12, fontweight="bold", color=INK)
    axs[0, 0].set_title("Loss: train vs validation", fontsize=12, pad=8)
    axs[0, 1].set_title("Validation PR-AUC (dot = epoch kept)", fontsize=12, pad=8)
    axs[0, 0].legend(fontsize=9, loc="center right")
    for ax in axs[-1]:
        ax.set_xlabel("Epoch", fontsize=11)
    for ax in axs.flat:
        ax.tick_params(labelsize=10)
    fig.tight_layout(h_pad=1.0)
    save(fig, "F16_training_curves_slide")


def f17_tuning():
    arch = [("mlp", "MLP", VIOLET), ("seq", "BidSeq Transformer", MAGENTA), ("gnn", "Firm GNN", YELLOW),
            ("cartelnet", "CartelNet", BLUE)]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    for i, (a, lab, c) in enumerate(arch):
        try:
            d = t(f"tuning_{a}.csv")
        except FileNotFoundError:
            continue
        x = i + np.random.default_rng(i).uniform(-0.15, 0.15, len(d))
        axs[0].scatter(x, d.val_ap, color=c, s=36, edgecolor=SURF, lw=1, zorder=3)
        b = d.val_ap.idxmax()
        axs[0].scatter(x[b], d.val_ap[b], s=150, facecolor="none", edgecolor=INK, lw=1.4, zorder=4)
        axs[0].text(i + 0.22, d.val_ap.max(), f"{d.val_ap.max():.3f}", fontsize=8.5, va="center", color=INK)
        axs[1].scatter(d.lr, d.val_ap, color=c, s=36, edgecolor=SURF, lw=1, label=lab, zorder=3)
    axs[0].set_xticks(range(4), [a[1] for a in arch])
    axs[0].set_ylabel("Best validation PR-AUC")
    axs[0].set_title("Random search: every trial", fontsize=11.5)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("Peak learning rate (log)")
    axs[1].set_title("Sensitivity to learning rate", fontsize=11.5)
    axs[1].legend(loc="lower left")
    fig.suptitle("Hyper-parameter tuning on the validation origin (test never touched)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "F17_tuning")


# ═══════════════════════════ results ═══════════════════════════
def f18_leaderboard(split="test"):
    d = t(f"{split}_metrics.csv").sort_values("pr_auc")
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    y = np.arange(len(d))
    cols = [MODEL_COLOR.get(m, KIND_COLOR[k] if k != "Benchmark" else "#b5b4ae") for m, k in zip(d.model, d.kind)]
    if "pr_auc_lo" in d:
        ax.hlines(y, d.pr_auc_lo, d.pr_auc_hi, color=cols, lw=2.2, alpha=0.6)
    ax.scatter(d.pr_auc, y, color=cols, s=70, zorder=3, edgecolor=SURF, lw=1.5)
    for yi, r in zip(y, d.itertuples()):
        ax.text(r.pr_auc_hi + 0.003, yi, f"{r.pr_auc:.3f}  ({r.lift_pr_auc:.1f}× base)", va="center", fontsize=8.5,
                color=INK)
    ax.set_yticks(y, [LABEL.get(m, m) for m in d.model])
    for tl, k in zip(ax.get_yticklabels(), d.kind):
        tl.set_fontweight("bold" if k in ("Deep learning", "Ensemble") else "normal")
    base = d.base_rate.iloc[0]
    ax.axvline(base, color=MUTED, ls="--", lw=1)
    ax.text(base, -0.75, " random", fontsize=8, color=INK2)
    ax.set_xlim(0, d.pr_auc_hi.max() * 1.35)
    ax.set_xlabel("PR-AUC (average precision) with 95% cartel-clustered bootstrap CI")
    when = "locked test origin 2024 (sanctions Jan 2025 – Sep 2026)" if split == "test" else "validation origin 2022"
    ax.set_title(f"Model leaderboard — {'test' if split == 'test' else 'validation'}")
    subtitle(ax, f"{when}; bold = deep learning; n = {int(d.n.iloc[0]):,} firms, {int(d.positives.iloc[0])} positives")
    save(fig, f"F18_leaderboard_{split}")


MAIN = ["D4_cartelnet", "E1_cartelnet_lgbm", "B5_lightgbm", "B1_logreg", "B0_activity_lr"]


CURVE_MODELS = ["D3_firm_gnn", "D4_cartelnet", "E1_cartelnet_lgbm", "B5_lightgbm", "B1_logreg", "B0_activity_lr"]
DEEP_BOLD = ("D3_firm_gnn", "D4_cartelnet")


def f19_pr_roc():
    pr, roc = t("test_curve_pr.csv"), t("test_curve_roc.csv")
    met = t("test_metrics.csv").set_index("model")
    base = met.base_rate.iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for m in CURVE_MODELS[::-1]:
        lw = 2.2 if m in DEEP_BOLD else 1.6
        d = pr[pr.model == m]
        if len(d):
            axs[0].plot(d.recall, d.precision, color=color(m), label=f"{LABEL[m]} (PR-AUC {met.pr_auc[m]:.3f})", lw=lw)
        d = roc[roc.model == m]
        if len(d):
            axs[1].plot(d.fpr, d.tpr, color=color(m), label=f"{LABEL[m]} (ROC-AUC {met.roc_auc[m]:.3f})", lw=lw)
    axs[0].axhline(base, color=MUTED, ls="--", lw=1)
    axs[0].set_xlabel("Recall")
    axs[0].set_ylabel("Precision")
    axs[0].set_ylim(0, 0.6)
    axs[0].set_title("Precision–recall (the metric that matters at 2% base rate)", fontsize=11.5)
    axs[1].plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    axs[1].set_xlabel("False-positive rate")
    axs[1].set_ylabel("True-positive rate")
    axs[1].set_title("ROC (curves bunch together when positives are rare)", fontsize=11.5)
    axs[0].legend(loc="upper right", fontsize=8.5)
    axs[1].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save(fig, "F19_pr_roc_curves")


def f20_precision_at_k():
    d = t("test_curve_p_at_k.csv")
    base = t("test_metrics.csv").base_rate.iloc[0]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for m in MAIN[::-1]:
        v = d[d.model == m]
        if len(v):
            ax.plot(v.k, v.precision * 100, color=color(m), lw=2.2 if m == "D4_cartelnet" else 1.6)
            ax.text(v.k.iloc[-1] + 20, v.precision.iloc[-1] * 100, LABEL[m], fontsize=8.5, va="center", color=INK)
    ax.axhline(base * 100, color=MUTED, ls="--", lw=1)
    ax.text(30, base * 100 + 0.6, f"random screening: {base:.1%}", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 2450)
    ax.set_xlabel("Firms flagged (top k)")
    ax.set_ylabel("Precision@k (%)")
    ax.set_title("Hit rate of an inspector's list")
    subtitle(ax, "Share of the top-k flagged firms that AMCU later sanctioned (locked test)")
    save(fig, "F20_precision_at_k")


def f21_gains():
    d = t("test_curve_gains.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in MAIN[::-1]:
        v = d[d.model == m]
        if len(v):
            ax.plot(v.share_screened * 100, v.recall * 100, color=color(m), label=LABEL[m], lw=2.2 if m == "D4_cartelnet" else 1.6)
    ax.plot([0, 100], [0, 100], color=MUTED, ls="--", lw=1, label="random")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 80)
    ax.set_xlabel("Firms screened (% of population, highest risk first)")
    ax.set_ylabel("Later-sanctioned firms captured (%)")
    ax.legend(loc="lower right")
    ax.set_title("Cumulative gains: screening the riskiest 10%")
    subtitle(ax, "How many of tomorrow's sanctioned firms an agency reaches for a given audit effort")
    save(fig, "F21_cumulative_gains")


def f22_paired():
    d = t("test_paired.csv")
    d = d[d.metric == "pr_auc"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    y = np.arange(len(d))
    sig = d.lo > 0
    ax.hlines(y, d.lo, d.hi, color=[BLUE if s else MUTED for s in sig], lw=2.4)
    ax.scatter(d.delta, y, color=[BLUE if s else MUTED for s in sig], s=55, zorder=3, edgecolor=SURF, lw=1.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [f"{LABEL[a]}  vs  {LABEL[b]}" for a, b in zip(d.a, d.b)])
    for yi, r in zip(y, d.itertuples()):
        ax.text(max(r.hi, 0) + 0.002, yi, f"{r.delta:+.3f}  p_Holm={r.p_holm:.3f}", va="center", fontsize=8.3, color=INK)
    ax.set_xlabel("Δ PR-AUC (A − B), 95% paired cluster-bootstrap CI")
    ax.set_xlim(d.lo.min() - 0.01, d.hi.max() + 0.045)
    ax.set_title("Is the added complexity worth it? Paired tests on the locked test")
    subtitle(ax, "Blue = 95% CI excludes zero. Top row is the pre-registered primary comparison (CartelNet vs logistic regression)")
    save(fig, "F22_paired_differences")


def f23_val_vs_test():
    v, te = t("val_metrics.csv"), t("test_metrics.csv")
    d = v.merge(te, on="model", suffixes=("_v", "_t"))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(d.lift_pr_auc_v, d.lift_pr_auc_t, color=[color(m) if m in MODEL_COLOR else "#b5b4ae" for m in d.model],
               s=70, edgecolor=SURF, lw=1.5, zorder=3)
    for r in d.itertuples():
        ax.annotate(LABEL[r.model], (r.lift_pr_auc_v, r.lift_pr_auc_t), xytext=(5, 3), textcoords="offset points",
                    fontsize=8, color=INK)
    lo, hi = min(d.lift_pr_auc_v.min(), d.lift_pr_auc_t.min()) * 0.9, max(d.lift_pr_auc_v.max(), d.lift_pr_auc_t.max()) * 1.08
    ax.plot([lo, hi], [lo, hi], color=MUTED, ls="--", lw=1)
    ax.set_xlabel("Validation lift (PR-AUC ÷ base rate)")
    ax.set_ylabel("Test lift (PR-AUC ÷ base rate)")
    ax.set_title("Does validation ranking carry to the test?")
    subtitle(ax, "Lift removes the base-rate difference between origins; diagonal = equal")
    save(fig, "F23_val_vs_test")


def f24_seed_spread():
    try:
        d = t("seed_spread.csv")
    except FileNotFoundError:
        return
    if d.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    models = [m for m in ["D1_mlp", "D2_bidseq_transformer", "D3_firm_gnn", "D4_cartelnet", "A1_cartelnet_no_identity",
                          "A2_cartelnet_no_graph"] if m in set(d.model)]
    for ax, split in zip(axs, ("val", "test")):
        for i, m in enumerate(models):
            v = d[(d.model == m) & (d.split == split)].pr_auc
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color=color(m), s=40, edgecolor=SURF)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=INK, lw=1.2)
        ax.set_xticks(range(len(models)), [LABEL[m] for m in models], rotation=25, ha="right")
        ax.set_title(f"{'Validation (dev seeds)' if split == 'val' else 'Test (refit seeds)'}", fontsize=11.5)
    axs[0].set_ylabel("PR-AUC per seed")
    fig.suptitle("Seed-to-seed variability (bar = mean; the reported model averages the seeds)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "F24_seed_spread")


def f25_audit():
    d = t("audit_budget.csv")
    models = [m for m in ["B3_redflag", "B1_logreg", "B5_lightgbm", "D4_cartelnet", "E1_cartelnet_lgbm"] if m in set(d.model)]
    budgets = sorted(d.budget_share.unique())
    fig, ax = plt.subplots(figsize=(10, 4.6))
    w = 0.8 / (len(models) + 1)
    x = np.arange(len(budgets))
    rnd = d[d.model == models[0]].sort_values("budget_share").random_hits.to_numpy()
    ax.bar(x - 0.4 + w / 2, rnd, w, color="#e6e5e0", label="random selection")
    for j, m in enumerate(models):
        v = d[d.model == m].sort_values("budget_share")
        ax.bar(x - 0.4 + w * (j + 1.5), v.hits, w, color=color(m) if m in MODEL_COLOR else "#b5b4ae", label=LABEL[m],
               edgecolor=SURF, lw=1)
    cn = d[d.model == "D4_cartelnet"].sort_values("budget_share")
    best = d[d.model == "B5_lightgbm"].sort_values("budget_share")
    jb = models.index("B5_lightgbm") if "B5_lightgbm" in models else 0
    for xi, r in zip(x, best.itertuples()):
        ax.text(xi - 0.4 + w * (jb + 1.5), r.hits + 4, f"{r.hits / max(r.random_hits, 1e-9):.1f}×", fontsize=8.5,
                color=INK, ha="center", va="bottom")
    ax.set_xticks(x, [f"top {b:.1%}\n({int(n):,} audits)" for b, n in zip(budgets, cn.audits)])
    ax.set_ylabel("Later-sanctioned firms found")
    ax.legend(ncol=3, loc="upper left")
    ax.set_title("Audit-budget view: cartelists found per inspection budget")
    subtitle(ax, "Label = best model's (LightGBM) multiple over random selection; locked test, 911 future-sanctioned firms")
    save(fig, "F25_audit_budget")


def f26_calibration():
    try:
        b, c = t("calibration_bins.csv"), t("calibration.csv")
    except FileNotFoundError:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    for m in ["B1_logreg", "B5_lightgbm", "D4_cartelnet"]:
        v = b[b.model == m]
        if len(v):
            axs[0].plot(v.pred * 100, v.obs * 100, "o-", color=color(m), label=LABEL[m], ms=5)
    mx = max(b.pred.max(), b.obs.max()) * 100 * 1.05
    axs[0].plot([0, mx], [0, mx], color=MUTED, ls="--", lw=1)
    axs[0].set_xlabel("Predicted probability (%) — Platt-scaled on validation")
    axs[0].set_ylabel("Observed sanction rate (%)")
    axs[0].legend()
    axs[0].set_title("Reliability (deciles of predicted risk)", fontsize=11.5)
    c = c.set_index("model").reindex([m for m in MODEL_COLOR if m in set(c.model)]).dropna(how="all")
    y = np.arange(len(c))
    axs[1].barh(y, c.brier_base_rate - c.brier, color=[color(m) for m in c.index], height=0.6)
    axs[1].set_yticks(y, [LABEL[m] for m in c.index])
    axs[1].set_xlabel("Brier skill vs predicting the base rate (higher = better)")
    axs[1].set_title("Probability quality", fontsize=11.5)
    fig.suptitle("Calibration on the locked test", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "F26_calibration")


def f27_subgroups():
    d = t("test_subgroups.csv")
    models = [m for m in ["B0_activity_lr", "B1_logreg", "B5_lightgbm", "D4_cartelnet"] if m in set(d.model)]
    panels = [("Size quintile (n bids)", "lift", "Lift (PR-AUC ÷ base rate)"),
              ("Identity link at T", "lift", "Lift (PR-AUC ÷ base rate)"),
              ("Case size", "recall@5%", "Recall at a 5% budget"),
              ("AMCU office", "recall@5%", "Recall at a 5% budget")]
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (g, metric, lab) in zip(axs.flat, panels):
        v = d[d.group == g]
        if v.empty:
            ax.axis("off")
            continue
        levels = sorted(v.level.unique())
        x = np.arange(len(levels))
        w = 0.8 / len(models)
        for j, m in enumerate(models):
            vv = v[v.model == m].set_index("level").reindex(levels)
            ax.bar(x - 0.4 + w * (j + 0.5), vv[metric], w, color=color(m), label=LABEL[m], edgecolor=SURF, lw=0.8)
        ax.set_xticks(x, [f"{l}\n(n+={int(v[v.level == l].positives.iloc[0])})" for l in levels],
                      rotation=20 if len(levels) > 5 else 0, ha="right" if len(levels) > 5 else "center", fontsize=8.3)
        ax.set_ylabel(lab, fontsize=9)
        ax.set_title(g, fontsize=11.5)
    axs[0, 0].legend(fontsize=8.5)
    fig.suptitle("Error analysis: where the screen works and where it is blind", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "F27_subgroups")


def f28_confusion():
    r = pd.read_parquet(TAB / "test_firm_ranks.parquet")
    if "D4_cartelnet" not in r:
        return
    flag = r.D4_cartelnet >= 0.95
    cm = pd.crosstab(r.y.astype(int), flag.astype(int)).reindex(index=[1, 0], columns=[1, 0]).fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.grid(False)
    ax.imshow(np.log1p(cm), cmap=SEQ)
    labs = [["True positive", "Missed (FN)"], ["False alarm (FP)", "True negative"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labs[i][j]}\n{int(cm[i, j]):,}", ha="center", va="center", fontsize=11,
                    color="white" if np.log1p(cm[i, j]) > np.log1p(cm).max() * 0.6 else INK)
    ax.set_xticks([0, 1], ["Flagged (top 5%)", "Not flagged"])
    ax.set_yticks([0, 1], ["Sanctioned later", "Not sanctioned"])
    prec = cm[0, 0] / max(cm[:, 0].sum(), 1)
    rec = cm[0, 0] / max(cm[0].sum(), 1)
    ax.set_title("CartelNet at a 5% audit budget")
    subtitle(ax, f"precision {prec:.1%} · recall {rec:.1%} · {prec / r.y.mean():.1f}× random")
    save(fig, "F28_confusion_matrix")


# ═══════════════════════════ interpretation ═══════════════════════════
def f29_shap():
    try:
        imp, bs = t("shap_lightgbm.csv"), t("shap_lightgbm_beeswarm.csv")
    except FileNotFoundError:
        return
    from .data import FAMILY_OF
    top = imp.head(15).iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    axs[0].barh(top.feature, top.mean_abs_shap, color=[FAMILY_COLOR[FAMILY_OF[f]] for f in top.feature], height=0.65)
    axs[0].set_xlabel("Mean |SHAP| (log-odds)")
    axs[0].set_title("LightGBM: global importance", fontsize=11.5)
    axs[0].legend(handles=[mpatches.Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], fontsize=8, loc="lower right")
    for i, f in enumerate(top.feature):
        v = bs[bs.feature == f]
        jit = np.random.default_rng(i).uniform(-0.28, 0.28, len(v))
        axs[1].scatter(v.shap, i + jit, c=v.pct, cmap=DIVERGING, s=5, alpha=0.7, vmin=0, vmax=1, linewidths=0)
    axs[1].set_yticks(range(len(top)), top.feature)
    axs[1].axvline(0, color=INK2, lw=1)
    axs[1].set_xlabel("SHAP value (→ higher risk)")
    axs[1].set_title("Direction (blue = low feature value, red = high)", fontsize=11.5)
    fig.suptitle("What drives the tree benchmark", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "F29_shap_lightgbm")


def f30_perm():
    rows = []
    for m in ["D4_cartelnet", "D3_firm_gnn", "D1_mlp", "D2_bidseq_transformer"]:
        f = TAB / f"perm_importance_{m}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
    if not rows:
        return
    d = pd.concat(rows)
    c = d[(d.model == "D4_cartelnet") & (d.family != "(none)")].sort_values("drop")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cols = [FAMILY_COLOR.get(f, "#86b6ef" if f.startswith("Sequence") else "#1c5cab") for f in c.family]
    ax.barh(c.family, c["drop"], color=cols, height=0.62)
    for i, v in enumerate(c["drop"]):
        ax.text(max(v, 0) + 0.00015, i, f"−{v:.4f}" if v >= 0 else f"+{-v:.4f}", va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Drop in test PR-AUC when the input is destroyed")
    ax.set_title("CartelNet: which evidence does it rely on?")
    subtitle(ax, "Permuting a tabular family across firms, removing a graph relation, or zeroing token features")
    save(fig, "F30_cartelnet_importance")


def f31_ig():
    try:
        d = t("ig_cartelnet.csv")
    except FileNotFoundError:
        return
    from .data import FAMILY_OF
    d["base"] = d.feature.str.replace("missing:", "")
    d = d.head(18).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    ax.barh(d.feature, d.ig, color=[FAMILY_COLOR.get(FAMILY_OF.get(b), MUTED) for b in d.base], height=0.65)
    ax.set_xlabel("Mean |integrated gradient| over the 3,000 highest-risk test firms")
    ax.legend(handles=[mpatches.Patch(color=c, label=f) for f, c in FAMILY_COLOR.items()], fontsize=8, loc="lower right")
    ax.set_title("CartelNet attributions (integrated gradients)")
    subtitle(ax, "Gradient flows through the GNN, so a firm's score also credits its neighbours' features")
    save(fig, "F31_integrated_gradients")


def f32_attention():
    try:
        d = t("attention_by_token.csv")
    except FileNotFoundError:
        return
    g = d.groupby("token_type").attn_ratio.median().sort_values()
    names = {"rival_shares_identifier": "rival shares a contact", "same_tender_file": "identical file in tender",
             "won": "bid won", "close_loser": "lost by < 3%", "single_bidder": "sole bidder", "disqualified": "disqualified"}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.barh([names.get(i, i) for i in g.index], g.values, color=[BLUE if v > 1 else MUTED for v in g.values], height=0.6)
    ax.axvline(1, color=INK2, lw=1)
    for i, v in enumerate(g.values):
        ax.text(v + 0.03, i, f"{v:.2f}×", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Attention on such bids ÷ attention on other bids (median over top-4,000 firms)")
    ax.set_title("Where the Transformer looks in a firm's bid history")
    subtitle(ax, "Attention-pooling weights of CartelNet's sequence branch")
    save(fig, "F32_attention")

    try:
        ex = t("attention_examples.csv")
    except FileNotFoundError:
        return
    exs = ex.example.unique()[:3]
    fig, axs = plt.subplots(len(exs), 1, figsize=(10, 1.6 * len(exs) + 0.8), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, e in zip(axs, exs):
        v = ex[ex.example == e]
        ax.bar(v.position, v.attention, color=np.where(v.rival_shares_identifier + v.same_tender_file > 0, RED,
                                                       np.where(v.won > 0, AQUA, LIGHTGREY)), width=0.85)
        ax.set_ylabel("attention", fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Top-ranked firm #{int(e) + 1} (later sanctioned)", fontsize=10)
    axs[-1].set_xlabel("Bid position (0 = most recent before the origin)")
    axs[0].legend(handles=[mpatches.Patch(color=RED, label="identity-linked bid"), mpatches.Patch(color=AQUA, label="won"),
                           mpatches.Patch(color=LIGHTGREY, label="other")], ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "F33_attention_examples")


def f34_tsne():
    try:
        d = t("tsne_cartelnet.csv")
    except FileNotFoundError:
        return
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6))
    for ax in axs:
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    n = d[d.label == 0]
    p = d[d.label == 1]
    axs[0].scatter(n.x, n.y_, s=4, color="#cfcec8", label="not sanctioned (sample)")
    axs[0].scatter(p.x, p.y_, s=9, color=BLUE, label="sanctioned 2025–26")
    axs[0].legend(markerscale=2.5, loc="lower left")
    axs[0].set_title("Learned representation, coloured by outcome", fontsize=11.5)
    sc = axs[1].scatter(d.x, d.y_, s=4, c=d.logit, cmap=SEQ)
    fig.colorbar(sc, ax=axs[1], shrink=0.7, label="CartelNet logit")
    axs[1].set_title("…and by predicted risk", fontsize=11.5)
    fig.suptitle("t-SNE of CartelNet's penultimate layer (locked test firms)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "F34_tsne_embeddings")


def f35_odds():
    try:
        d = t("lr_coefficients.csv")
    except FileNotFoundError:
        return
    d = d[~d.feature.str.startswith("missing:")]
    d = d.reindex(d.coef_per_sd.abs().sort_values(ascending=False).index).head(18).sort_values("coef_per_sd")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(d.feature, d.odds_ratio_per_sd - 1, left=1, color=[RED if v > 1 else BLUE for v in d.odds_ratio_per_sd], height=0.6)
    ax.axvline(1, color=INK2, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio per 1 SD (log scale)")
    ax.set_title("Logistic-regression benchmark: odds ratios")
    subtitle(ax, "Final refit; standardised signed-log features; conditional on all other features")
    save(fig, "F35_lr_odds_ratios")


def f36_refit():
    try:
        d = t("test_dev_vs_refit.csv")
    except FileNotFoundError:
        return
    d = d.sort_values("test_ap_refit")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    y = np.arange(len(d))
    ax.hlines(y, d.test_ap_dev_model, d.test_ap_refit, color=LIGHTGREY, lw=2)
    ax.scatter(d.test_ap_dev_model, y, color=MUTED, s=35, label="trained on 2018–20 only", zorder=3)
    ax.scatter(d.test_ap_refit, y, color=BLUE, s=45, label="refit on 2018–22", zorder=3)
    ax.set_yticks(y, [LABEL[m] for m in d.model])
    ax.set_xlabel("Test PR-AUC")
    ax.legend()
    ax.set_title("Refitting on more recent data")
    subtitle(ax, "Same hyper-parameters; the refit adds the 2021 and 2022 origins")
    save(fig, "F36_refit_effect")


ALL_FIGS = [f01_volume, f02_labels_timeline, f03_split_design, f04_imbalance, f05_timing_artefact, f06_univariate,
            f07_distributions, f08_corr, f09_missing, f10_identity, f11_degrees, f12_ego, f13_lot_cv, f14_case_sizes,
            f15_architecture, f16_training_curves, f16_training_curves_slide, f17_tuning, f18_leaderboard, lambda: f18_leaderboard("val"),
            f19_pr_roc, f20_precision_at_k, f21_gains, f22_paired, f23_val_vs_test, f24_seed_spread, f25_audit,
            f26_calibration, f27_subgroups, f28_confusion, f29_shap, f30_perm, f31_ig, f32_attention, f34_tsne,
            f35_odds, f36_refit]


def run(only: list | None = None) -> None:
    for f in ALL_FIGS:
        try:
            f()
        except FileNotFoundError as e:
            print(f"skip {getattr(f, '__name__', 'fig')}: {e.filename}")
        except Exception:
            print(f"FAILED {getattr(f, '__name__', 'fig')}")
            traceback.print_exc()
    print(f"{len(DONE)} figures: {DONE}")
