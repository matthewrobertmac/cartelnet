"""Aggregate insights for the dashboard's "Why firms rank high" and "Map" chapters (public-safe: aggregates only).

Inputs : outputs/tables/test_firm_ranks.parquet (locked-test percentiles + firm descriptors, origin 2024-12-31)
         data/interim/bids.parquet (supplier and buyer regions of every competitive bid)
         scratchpad geoBoundaries ADM1 file (OpenStreetMap / ODbL), simplified here
Outputs: webapp/insights.json, webapp/ukraine.json
Run    : .venv/bin/python webapp/build_insights.py <path to geoBoundaries geojson>
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "webapp"
R = pd.read_parquet(ROOT / "outputs/tables/test_firm_ranks.parquet")
y = R.y.values
base = y.mean()
M = {"B5_lightgbm": "LightGBM", "D3_firm_gnn": "Firm GNN", "D4_cartelnet": "CartelNet", "B1_logreg": "Logistic regression"}

EN = {"м. Київ": "Kyiv", "Київська область": "Kyiv Oblast", "Дніпропетровська область": "Dnipropetrovsk Oblast", "Харківська область": "Kharkiv Oblast",
      "Львівська область": "Lviv Oblast", "Одеська область": "Odessa Oblast", "Полтавська область": "Poltava Oblast", "Запорізька область": "Zaporizhia Oblast",
      "Вінницька область": "Vinnytsia Oblast", "Черкаська область": "Cherkasy Oblast", "Хмельницька область": "Khmelnytskyi Oblast",
      "Житомирська область": "Zhytomyr Oblast", "Івано-Франківська область": "Ivano-Frankivsk Oblast", "Сумська область": "Sumy Oblast",
      "Чернігівська область": "Chernihiv Oblast", "Миколаївська область": "Mykolaiv Oblast", "Волинська область": "Volyn Oblast",
      "Рівненська область": "Rivne Oblast", "Донецька область": "Donetsk Oblast", "Кіровоградська область": "Kirovohrad Oblast",
      "Закарпатська область": "Zakarpattia Oblast", "Тернопільська область": "Ternopil Oblast", "Чернівецька область": "Chernivtsi Oblast",
      "Херсонська область": "Kherson Oblast", "Луганська область": "Luhansk Oblast", "Автономна Республіка Крим": "Autonomous Republic of Crimea",
      "м. Севастополь": "Sevastopol"}
LABEL = {v: (v.replace(" Oblast", "").replace("Odessa", "Odesa").replace("Autonomous Republic of Crimea", "Crimea")) for v in EN.values()}
LABEL["Kyiv"] = "Kyiv city"


def lift(mask, col="B5_lightgbm"):
    yy = y[mask]
    if yy.sum() < 3 or yy.sum() == len(yy):
        return None
    return float(ap(yy, R[col].values[mask]) / yy.mean())


out = {"base_rate": base, "n": int(len(R)), "positives": int(y.sum())}

# ---------- 1. size ----------
R["size_dec"] = pd.qcut(R.n_bids.rank(method="first"), 10, labels=False)
edges = R.groupby("size_dec").n_bids.agg(["min", "max"])
top1 = R.B5_lightgbm >= R.B5_lightgbm.quantile(0.99)
top5 = R.B5_lightgbm >= R.B5_lightgbm.quantile(0.95)
rows = []
for d, g in R.groupby("size_dec"):
    m = (R.size_dec == d).values
    rows.append({"decile": int(d) + 1, "bids_min": int(edges.loc[d, "min"]), "bids_max": int(edges.loc[d, "max"]), "firms": int(m.sum()),
                 "positives": int(y[m].sum()), "rate": float(y[m].mean()),
                 "share_of_flags_top1": float(top1[m].sum() / top1.sum()), "share_of_flags_top5": float(top5[m].sum() / top5.sum()),
                 "share_of_positives": float(y[m].sum() / y.sum()), "mean_pct": float(R.B5_lightgbm[m].mean()),
                 "lift": {k: lift(m, k) for k in M}})
out["size"] = rows
# size-only ranking vs model; size-adjusted ranking = model percentile within the firm's size decile
within = R.groupby("size_dec").B5_lightgbm.rank(pct=True).values
out["size_summary"] = {
    "ap_model": float(ap(y, R.B5_lightgbm)), "ap_size_only": float(ap(y, R.n_bids)), "ap_activity_lr": float(ap(y, R.B0_activity_lr)),
    "ap_within_size": float(ap(y, within)), "spearman_size_model": float(R[["n_bids", "B5_lightgbm"]].corr("spearman").iloc[0, 1]),
    "top1_from_top_size_decile": float(top1[(R.size_dec == 9).values].sum() / top1.sum()),
    "pos_from_top_size_decile": float(y[(R.size_dec == 9).values].sum() / y.sum()),
}

# ---------- 2. geography ----------
R["reg"] = R.firm_region.map(EN)
dec_rate = R.groupby("size_dec").y.transform("mean")               # expected rate given size alone
reg_rows = []
for reg, g in R[R.reg.notna()].groupby("reg"):
    m = (R.reg == reg).values
    exp = float(dec_rate[m].sum())
    reg_rows.append({"key": reg, "label": LABEL[reg], "firms": int(m.sum()), "positives": int(y[m].sum()), "rate": float(y[m].mean()),
                     "expected_from_size": exp, "oe": float(y[m].sum() / exp) if exp > 0 else None,
                     "flags_top1": int(top1[m].sum()), "flag_ratio": float(top1[m].sum() / (0.01 * m.sum())),
                     "precision_top1": float(y[m & top1.values].mean()) if (m & top1.values).sum() else None,
                     "mean_pct": float(R.B5_lightgbm[m].mean()), "lift": lift(m), "median_bids": float(np.median(R.n_bids[m]))})
out["regions"] = sorted(reg_rows, key=lambda r: -r["firms"])
# geography-only upper bound: each firm scored by its region's TRUE test-period rate (in-sample, optimistic)
reg_rate = R.groupby("reg").y.transform("mean").fillna(base)
size_reg = R.groupby(["size_dec", "reg"]).y.transform("mean").fillna(dec_rate)
out["geo_summary"] = {"ap_region_oracle": float(ap(y, reg_rate)), "ap_size_region_oracle": float(ap(y, size_reg)),
                      "ap_model": float(ap(y, R.B5_lightgbm)), "unknown_region": int(R.reg.isna().sum())}

# ---------- 3. what the evidence looks like ----------
def profile(col, bins, labels):
    c = pd.cut(R[col], bins=bins, labels=labels, include_lowest=True, right=False)
    res = []
    for lab_ in labels:
        m = (c == lab_).values
        if m.sum() < 50:
            continue
        res.append({"bin": lab_, "firms": int(m.sum()), "rate": float(y[m].mean()), "mean_pct": float(R.B5_lightgbm[m].mean()),
                    "share_top1": float(top1[m].mean())})
    return res

inf = np.inf
out["profiles"] = [
    {"key": "n_identity_links", "title": "Contacts shared with other bidders", "unit": "links",
     "rows": profile("n_identity_links", [0, 1, 3, 10, 50, inf], ["0", "1–2", "3–9", "10–49", "50+"])},
    {"key": "n_shared_file_same_tender", "title": "Identical files inside the same tender", "unit": "rivals",
     "rows": profile("n_shared_file_same_tender", [0, 1, 2, 5, inf], ["0", "1", "2–4", "5+"])},
    {"key": "cobid_degree", "title": "Distinct co-bidding rivals", "unit": "rivals",
     "rows": profile("cobid_degree", [0, 2, 5, 20, 100, inf], ["0–1", "2–4", "5–19", "20–99", "100+"])},
    {"key": "win_rate", "title": "Win rate", "unit": "",
     "rows": profile("win_rate", [0, 0.0001, 0.2, 0.4, 0.6, 0.8, 1.0001], ["0", "<20%", "20–40", "40–60", "60–80", "80%+"])},
    {"key": "share_close_loser", "title": "Share of losses within 1% of the winner", "unit": "",
     "rows": profile("share_close_loser", [0, 0.0001, 0.1, 0.25, 0.5, 1.0001], ["none", "<10%", "10–25%", "25–50%", "50%+"])},
    {"key": "is_sole_trader", "title": "Legal form", "unit": "",
     "rows": profile("is_sole_trader", [0, 0.5, 1.01], ["company", "sole trader"])},
]

# ---------- 4. flows between oblasts (map) ----------
c = duckdb.connect()
fl = c.execute(f"""
  SELECT firm_region AS s, buyer_region AS b, count(*) AS bids, count(DISTINCT lot_id) AS lots, count(DISTINCT edrpou) AS firms
  FROM read_parquet('{ROOT / 'data/interim/bids.parquet'}')
  WHERE event_date >= TIMESTAMP '2022-01-01' AND event_date < TIMESTAMP '2025-01-01'
  GROUP BY 1, 2""").df()
hi = set(R.index[top1.values])  # index positions only; flows for flagged firms need codes -> use explorer-free approach below
fl["s"] = fl.s.map(EN)
fl["b"] = fl.b.map(EN)
fl = fl.dropna()
fl = fl.groupby(["s", "b"], as_index=False)[["bids", "lots", "firms"]].sum()
home = fl[fl.s == fl.b].set_index("s").bids
tot = fl.groupby("s").bids.sum()
for r in out["regions"]:
    r["bids_out"] = int(tot.get(r["key"], 0) - home.get(r["key"], 0))
    r["bids_total"] = int(tot.get(r["key"], 0))
    r["share_outside"] = float(r["bids_out"] / r["bids_total"]) if r["bids_total"] else None
out["flows"] = [{"s": r.s, "b": r.b, "bids": int(r.bids), "lots": int(r.lots), "firms": int(r.firms)} for r in fl[fl.s != fl.b].itertuples() if r.bids >= 200]
out["labels"] = LABEL
out["uk"] = {v: k for k, v in EN.items()}

(W / "insights.json").write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
print("insights.json", round((W / "insights.json").stat().st_size / 1e3), "KB")

# ---------- 5. geometry ----------
if len(sys.argv) > 1:
    g = json.loads(Path(sys.argv[1]).read_text())

    def ring(rr):
        pts, last = [], None
        for x, yv in rr:
            p = (round(x, 3), round(yv, 3))
            if p != last:
                pts.append(list(p))
                last = p
        return pts[::-1]  # d3-geo wants clockwise exterior rings; RFC 7946 files are counter-clockwise

    feats = []
    for f in g["features"]:
        geo = f["geometry"]
        if geo["type"] == "Polygon":
            coords = [ring(r) for r in geo["coordinates"]]
        else:
            coords = [[ring(r) for r in poly] for poly in geo["coordinates"]]
        feats.append({"type": "Feature", "properties": {"key": f["properties"]["shapeName"]}, "geometry": {"type": geo["type"], "coordinates": coords}})
    (W / "ukraine.json").write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")))
    print("ukraine.json", round((W / "ukraine.json").stat().st_size / 1e3), "KB")
