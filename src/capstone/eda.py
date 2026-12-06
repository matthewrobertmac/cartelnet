"""
Stage `eda`: exploratory data analysis tables (each figure in `figures` reads one of these CSVs).

Only training-side data drive modelling choices; the test-origin summaries here are counts
(population size, base rate) that do not involve scores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .common import INT, ORIGINS, RAW, TAB, TRAIN, VAL, duck, log, read_metrics, update_metrics
from .data import ALL, FAMILY_OF, firms, panel
from .labels import decisions


def run() -> None:
    c = duck()
    b = f"read_parquet('{INT / 'bids.parquet'}')"
    # 1. data volume by year and procedure
    c.execute(f"""COPY (SELECT year(event_date) AS year,
        CASE WHEN method = 'priceQuotation' THEN 'Price quotation' WHEN method = 'belowThreshold' THEN 'Below threshold'
             WHEN method LIKE 'aboveThreshold%' THEN 'Open above threshold' ELSE 'Other competitive' END AS procedure,
        count(*) AS bids, count(DISTINCT tender_hash_id || lot_id) AS lots, count(DISTINCT edrpou) AS firms,
        sum(won * amount) / 1e9 AS won_value_bn_uah
        FROM {b} GROUP BY ALL ORDER BY 1, 2) TO '{TAB / 'eda_volume.csv'}' (HEADER)""")
    # 2. bidders per lot
    c.execute(f"""COPY (SELECT least(n_bidders, 10) AS bidders, count(DISTINCT tender_hash_id || lot_id) AS lots
        FROM {b} GROUP BY 1 ORDER BY 1) TO '{TAB / 'eda_bidders_per_lot.csv'}' (HEADER)""")
    # 3. the timing artefact that made us drop timing screens (raw submission timestamps)
    c.execute(f"""COPY (
        WITH x AS (SELECT r.tender_hash_id, r.lot_id, r.bid_date, year(l.event_date) AS year
                   FROM read_parquet('{RAW}/bids.parquet') r JOIN (SELECT DISTINCT tender_hash_id, lot_id, event_date FROM {b}) l
                   USING (tender_hash_id, lot_id) WHERE r.bid_date IS NOT NULL),
        g AS (SELECT year, abs(epoch(bid_date) - epoch(lag(bid_date) OVER (PARTITION BY tender_hash_id, lot_id ORDER BY bid_date))) / 60 AS gap FROM x)
        SELECT year, avg((gap <= 10)::INT) AS share_within_10min, median(gap) AS median_gap_min, count(*) AS n
        FROM g WHERE gap IS NOT NULL GROUP BY 1 ORDER BY 1) TO '{TAB / 'eda_timing_artefact.csv'}' (HEADER)""")
    # 4. price screens on lots: CV distribution (Imhof) by later-sanctioned involvement
    dec = decisions()
    sanctioned = set(dec.edrpou)
    c.register("sanc", pd.DataFrame({"edrpou": sorted(sanctioned)}))
    c.execute(f"""COPY (
        WITH lot_s AS (SELECT tender_hash_id, lot_id, max((edrpou IN (SELECT edrpou FROM sanc))::INT) AS any_sanctioned FROM {b} GROUP BY 1, 2)
        SELECT CASE WHEN any_sanctioned = 1 THEN 'Lot with a sanctioned bidder' ELSE 'Other lots' END AS grp,
               least(floor(cv * 100) / 100, 0.6) AS cv_bin, count(*) AS lots
        FROM read_parquet('{INT / 'lot_screens.parquet'}') JOIN lot_s USING (tender_hash_id, lot_id)
        WHERE cv IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2) TO '{TAB / 'eda_lot_cv.csv'}' (HEADER)""")

    # 5. labels: decisions per year and office, case sizes, decision lag to first snapshot
    dy = dec.assign(year=dec.decision_date.dt.year).groupby(["year", "office"]).agg(
        firms=("edrpou", "nunique"), decisions=("dec_id", "nunique")).reset_index()
    dy.to_csv(TAB / "eda_decisions_by_year_office.csv", index=False)
    sizes = dec.groupby("dec_id").edrpou.nunique().clip(upper=6).value_counts().sort_index()
    sizes.rename_axis("firms_per_decision").rename("decisions").reset_index().to_csv(TAB / "eda_case_sizes.csv", index=False)

    # 6. populations and class balance per origin
    pops = read_metrics()["populations"]
    rows = []
    for T in ORIGINS:
        p = pops[T]
        role = "test" if T == "2024-12-31" else "validation" if T == VAL else "train" if T in TRAIN else "final-fit only"
        rows.append({"origin": T, "role": role, "firms": p["firms"], "population": p["population"],
                     "already_sanctioned": p["already_sanctioned"], "positives": p["positives"],
                     "base_rate": p["base_rate"], "label_end": p["label_end"], "positive_cases": p["positive_components"],
                     "cobid_edges": p["graph"]["cobid_edges"], "ident_edges": p["graph"]["ident_edges"],
                     "mean_seq_len": p["sequence"]["mean_len"], "share_seq_truncated": p["sequence"]["share_truncated"]})
    pd.DataFrame(rows).to_csv(TAB / "eda_populations.csv", index=False)

    # 7. feature profile on the TRAINING panel: positives vs others, effect size, missingness
    tr = panel(TRAIN)
    rows = []
    for col in ALL:
        x = tr[col]
        pos, neg = x[tr.y == 1].dropna(), x[tr.y == 0].dropna()
        auc = mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)) if len(pos) and len(neg) else np.nan
        rows.append({"feature": col, "family": FAMILY_OF[col], "missing": float(x.isna().mean()),
                     "median_pos": float(pos.median()), "median_neg": float(neg.median()),
                     "mean_pos": float(pos.mean()), "mean_neg": float(neg.mean()), "univariate_auc": float(auc)})
    prof = pd.DataFrame(rows)
    prof.to_csv(TAB / "eda_feature_profile.csv", index=False)
    tr[ALL].corr(method="spearman").to_csv(TAB / "eda_feature_corr.csv")
    # samples for distribution plots (training panel only)
    rng = np.random.default_rng(0)
    neg_idx = rng.choice(np.flatnonzero(tr.y == 0), 20000, replace=False)
    smp = pd.concat([tr[tr.y == 1], tr.iloc[neg_idx]])
    smp[["y"] + ALL].to_parquet(TAB / "eda_sample_train.parquet", index=False)

    # 8. identity evidence prevalence by label on every origin
    rows = []
    for T in ORIGINS:
        f = firms(T)
        f = f[f.seed_sanctioned == 0]
        for lab, g in f.groupby("y"):
            rows.append({"origin": T, "y": int(lab), "any_identity_link": float((g.n_identity_links > 0).mean()),
                         "same_tender_file": float((g.n_shared_file_same_tender > 0).mean()),
                         "shared_email_or_phone": float(((g.n_shared_email + g.n_shared_phone) > 0).mean()),
                         "median_bids": float(g.n_bids.median())})
    pd.DataFrame(rows).to_csv(TAB / "eda_identity_by_label.csv", index=False)

    # 9. degree distributions + sequence lengths (validation origin)
    f = firms(VAL)
    g = np.load(f"{INT.parent / 'features' / f'graph_{VAL}.npz'}")
    n = len(f)
    dc = np.bincount(np.r_[g["cob_src"], g["cob_dst"]], minlength=n)
    di = np.bincount(np.r_[g["idn_src"], g["idn_dst"]], minlength=n)
    s = np.load(INT.parent / "features" / f"seq_{VAL}.npz")["lengths"]
    pd.DataFrame({"cobid_degree": dc, "ident_degree": di, "seq_len": s, "y": f.y, "pop": f.seed_sanctioned == 0}) \
        .to_parquet(TAB / "eda_graph_val.parquet", index=False)

    # 10. an anonymised ego network around a later-sanctioned case at the validation origin (for a figure)
    pos = f[(f.y == 1) & (f.n_identity_links > 0) & (f.cases_size >= 3)]
    if len(pos):
        comp = pos.comp.value_counts().index[0]
        members = set(np.flatnonzero((f.comp == comp).to_numpy()))
        edges = []
        for kind in ("cob", "idn"):
            a, bb = g[f"{kind}_src"], g[f"{kind}_dst"]
            m = np.isin(a, list(members)) | np.isin(bb, list(members))
            for u, v in zip(a[m], bb[m]):
                edges.append((int(u), int(v), kind))
        e = pd.DataFrame(edges, columns=["u", "v", "kind"])
        # keep the 2-hop-free ego net: members + their direct neighbours, cap neighbours by degree
        nodes = sorted(set(e.u) | set(e.v))
        nd = pd.DataFrame({"node": nodes})
        nd["role"] = np.where(nd.node.isin(members), "sanctioned later (same case)",
                              np.where(f.y.to_numpy()[nd.node] == 1, "sanctioned later (other case)",
                                       np.where(f.seed_sanctioned.to_numpy()[nd.node] == 1, "sanctioned before T", "not sanctioned")))
        nd["n_bids"] = f.n_bids.to_numpy()[nd.node]
        relabel = {u: i for i, u in enumerate(nodes)}
        e[["u", "v"]] = e[["u", "v"]].map(relabel.get)
        nd["node"] = nd.node.map(relabel)
        e.to_csv(TAB / "eda_ego_edges.csv", index=False)
        nd.to_csv(TAB / "eda_ego_nodes.csv", index=False)
    update_metrics("eda", {"univariate_auc_top": prof.sort_values("univariate_auc", key=lambda s: (s - 0.5).abs(),
                                                                  ascending=False).head(10)[["feature", "univariate_auc"]].to_dict("records")})
    log("eda tables written")
