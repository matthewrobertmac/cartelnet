"""E8 step 2: out-of-sample premium of lots won by high-risk firms (2025-01-01 .. 2026-09-21).

premium = y - fair_pred, y = log(winning bid / lot estimate).
Estimators (FWL): beta = sum(T~ p~) / sum(T~^2), where ~ = demeaned by the fixed effects of the spec
  raw   : intercept only
  cell  : CPV2 x buyer region x procedure x size quintile cells
  buyer : buyer fixed effects
  both  : buyer + cell (alternating projections)
Bootstrap clustered by buyer (multinomial buyer weights on per-buyer sufficient statistics; the FE demeaning is
done once on the full sample, exact for buyer FE and a standard approximation for the cell FE).

Usage: analyze.py <lots_e8.parquet (with ids)> <preds_dir> <outdir>
"""
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = "/Users/taras/DeepLearning/cartel-capstone"
lots_p, pred_dir, out = sys.argv[1:4]
B = 1000
rng = np.random.default_rng(20261119)
T0 = time.time()
SCORERS = {"D4_cartelnet": "CartelNet (D4)", "B5_lightgbm": "LightGBM (B5)", "B1_logreg": "Logistic reg. (B1)"}
FAIR = ["mlp_nocomp", "mlp_comp", "lgb_nocomp", "lgb_comp"]


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


L = pd.read_parquet(lots_p)
TAG = sys.argv[4] if len(sys.argv) > 4 else "all"
P = pd.read_parquet(f"{pred_dir}/preds_{TAG}.parquet")
assert len(P) == len(L)
for c in FAIR:
    L["pred_" + c] = P[c].values
L["date"] = pd.to_datetime(L.event_date)
pre24 = L[(L.date >= "2024-01-01") & (L.date < "2025-01-01")].copy()
for c in FAIR:
    pre24["hold_" + c] = P.loc[pre24.index, c + "_hold"].values
O = L[(L.date >= "2025-01-01") & (L.date < "2026-09-22")].reset_index(drop=True)
log("OOS lots", len(O))
qs = np.quantile(np.log(L.lot_value[L.date < "2025-01-01"]), [0.2, 0.4, 0.6, 0.8])
O["size5"] = np.digitize(np.log(O.lot_value), qs)
O["cell"] = pd.factorize(O.cpv2.fillna("na") + "|" + O.buyer_region.fillna("na") + "|" + O.method + "|" + O.size5.astype(str))[0]
O["bid"] = pd.factorize(O.buyer)[0]
O["log_priced"] = np.log(O.n_priced.clip(1, 30))
for c in FAIR:
    O["prem_" + c] = O.y - O["pred_" + c]

# ---------------- risk groups ----------------
avail = {}
for s in SCORERS:
    f = f"{ROOT}/outputs/scores/test__{s}.parquet"
    try:
        sc = pd.read_parquet(f)
    except FileNotFoundError:
        log("missing scores", s); continue
    sc["pct"] = sc.score.rank(pct=True, method="average")
    m = dict(zip(sc.edrpou, sc.pct))
    O[f"pct_{s}"] = O.winner.map(m)
    avail[s] = int(len(sc))
log("scorers", avail)


def demean(v, groups, iters=1):
    v = v.astype(float).copy()
    if not groups:
        return v - v.mean()
    for _ in range(iters):
        for g in groups:
            v = v - pd.Series(v).groupby(g).transform("mean").values
    return v


SPECS = {"raw": [], "cell": ["cell"], "buyer": ["bid"], "both": ["bid", "cell"]}
W = rng.multinomial(O.bid.max() + 1, np.ones(O.bid.max() + 1) / (O.bid.max() + 1), size=B).T  # buyers x B
bid = O.bid.values
nb = bid.max() + 1


def per_buyer(x):
    return np.bincount(bid, weights=x, minlength=nb)


def fwl(t, p, spec, cache={}):
    """beta, CI, se for the coefficient of indicator t on outcome p under spec."""
    g = [O[c].values for c in SPECS[spec]]
    it = 1 if len(g) <= 1 else 8
    tt = demean(t, g, it)
    key = (id(p), spec)
    if key not in cache:
        cache[key] = demean(p, g, it)
    pp = cache[key]
    A, Bs = per_buyer(tt * pp), per_buyer(tt * tt)
    beta = A.sum() / Bs.sum()
    bb = (A @ W) / (Bs @ W)
    lo, hi = np.percentile(bb, [2.5, 97.5])
    return {"beta": float(beta), "lo": float(lo), "hi": float(hi), "se": float(bb.std()), "n_treated": int(t.sum())}


res = {"n_oos_lots": int(len(O)), "n_oos_buyers": int(nb), "oos_period": [str(O.date.min().date()), str(O.date.max().date())],
       "bootstrap": B, "scorers": avail, "estimates": {}, "deciles": {}, "mechanism": {}, "uah": {}}
outcomes = {f"premium_{c}": O["prem_" + c].values for c in FAIR}
outcomes["raw_log_ratio"] = O.y.values
for s in avail:
    pct = O[f"pct_{s}"].values
    scored = ~np.isnan(pct)
    res.setdefault("coverage", {})[s] = {"lots_with_scored_winner": int(scored.sum()),
                                         "share": float(scored.mean())}
    for gname, thr in [("top1", 0.99), ("top5", 0.95), ("top10", 0.90)]:
        t = (np.nan_to_num(pct, nan=0) > thr).astype(float)
        for oname, y in outcomes.items():
            for spec in SPECS:
                r = fwl(t, y, spec)
                res["estimates"][f"{s}|{gname}|{oname}|{spec}"] = r
        log(s, gname, "n lots", int(t.sum()), {k: round(v["beta"], 4) for k, v in res["estimates"].items()
                                                if k.startswith(f"{s}|{gname}|premium_mlp_nocomp|")})
    # ----- dose-response: residualised (buyer+cell FE) premium per decile, plus raw mean -----
    dec = np.where(scored, np.minimum((np.nan_to_num(pct) * 10).astype(int), 9) + 1, 0)  # 0 = unscored winner
    top1 = scored & (pct > 0.99)
    for c in ["mlp_nocomp", "mlp_comp", "lgb_nocomp"]:
        p = O["prem_" + c].values
        rows = []
        for spec in ["raw", "both"]:
            g = [O[k].values for k in SPECS[spec]]
            pp = demean(p, g, 8 if len(g) > 1 else 1) if spec != "raw" else p - p.mean()
            for d, mask in [(d, dec == d) for d in range(11)] + [("top1%", top1)]:
                S, N = per_buyer(pp * mask), per_buyer(mask.astype(float))
                bb = (S @ W) / (N @ W)
                rows.append({"spec": spec, "group": str(d), "n": int(mask.sum()), "mean": float(S.sum() / N.sum()),
                             "lo": float(np.percentile(bb, 2.5)), "hi": float(np.percentile(bb, 97.5))})
        res["deciles"][f"{s}|{c}"] = rows
    # ----- mechanism / screens: competition and bid dispersion -----
    t = (np.nan_to_num(pct, nan=0) > 0.95).astype(float)
    for oname, y in {"log_n_priced": O.log_priced.values, "single_bidder": (O.n_priced == 1).astype(float).values}.items():
        res["mechanism"][f"{s}|top5|{oname}|both"] = fwl(t, y, "both")
    cvm = O.screen_cv.notna().values
    if cvm.sum() > 1000:
        yy = O.screen_cv.fillna(0).values
        tt = t * cvm
        # restrict to lots with a CV screen: reuse fwl on subset via masking weights (cell+buyer FE on subset)
        sub = O[cvm]
        g = [sub.bid.values, sub.cell.values]
        ttd, ppd = demean(tt[cvm], g, 8), demean(yy[cvm], g, 8)
        A = np.bincount(sub.bid.values, weights=ttd * ppd, minlength=nb)
        Bs = np.bincount(sub.bid.values, weights=ttd * ttd, minlength=nb)
        bb = (A @ W) / (Bs @ W)
        res["mechanism"][f"{s}|top5|bid_cv|both"] = {"beta": float(A.sum() / Bs.sum()), "lo": float(np.percentile(bb, 2.5)),
                                                    "hi": float(np.percentile(bb, 97.5)), "n_lots": int(cvm.sum()),
                                                    "mean_cv": float(yy[cvm].mean())}
    # ----- UAH: implied overcharge on flagged lots -----
    for gname, thr in [("top1", 0.99), ("top5", 0.95)]:
        t = (np.nan_to_num(pct, nan=0) > thr)
        amt = float(O.win_amount[t].sum())
        for c in ["mlp_nocomp", "mlp_comp"]:
            r = res["estimates"][f"{s}|{gname}|premium_{c}|both"]
            f = lambda b: amt * (1 - np.exp(-b))
            res["uah"][f"{s}|{gname}|{c}"] = {"won_value_uah": amt, "n_lots": int(t.sum()),
                                              "premium_pct": float(np.expm1(r["beta"]) * 100),
                                              "premium_pct_lo": float(np.expm1(r["lo"]) * 100),
                                              "premium_pct_hi": float(np.expm1(r["hi"]) * 100),
                                              "overcharge_uah": f(r["beta"]), "overcharge_uah_lo": f(r["lo"]),
                                              "overcharge_uah_hi": f(r["hi"])}

# subsample robustness: lots with >= 2 priced bids (genuinely contested)
if "D4_cartelnet" in avail:
    pct = O["pct_D4_cartelnet"].values
    m2 = (O.n_priced >= 2).values
    sub = O[m2]
    g = [sub.bid.values, sub.cell.values]
    for gname, thr in [("top1", 0.99), ("top5", 0.95)]:
        t = (np.nan_to_num(pct[m2], nan=0) > thr).astype(float)
        for c in ["mlp_nocomp", "mlp_comp"]:
            ttd, ppd = demean(t, g, 8), demean(sub["prem_" + c].values, g, 8)
            A = np.bincount(sub.bid.values, weights=ttd * ppd, minlength=nb)
            Bs = np.bincount(sub.bid.values, weights=ttd * ttd, minlength=nb)
            bb = (A @ W) / (Bs @ W)
            res["estimates"][f"D4_cartelnet|{gname}|premium_{c}|both|contested_only"] = {
                "beta": float(A.sum() / Bs.sum()), "lo": float(np.percentile(bb, 2.5)), "hi": float(np.percentile(bb, 97.5)),
                "n_treated": int(t.sum()), "n_lots": int(m2.sum())}

# fair-model diagnostics on the 2024 holdout and OOS
diag = {}
for c in FAIR:
    h = pre24["hold_" + c].values
    e = pre24.y.values - h
    diag[c] = {"hold2024_r2": float(1 - np.mean(e ** 2) / np.var(pre24.y)), "hold2024_bias": float(e.mean()),
               "oos_r2": float(1 - np.mean(O["prem_" + c] ** 2) / np.var(O.y)), "oos_bias": float(O["prem_" + c].mean())}
res["fair_diag"] = diag
json.dump(res, open(f"{out}/analysis.json", "w"), indent=1)
# compact frames for figures (no identifiers)
keep = ["y", "n_priced", "method", "size5"] + [f"prem_{c}" for c in FAIR] + [f"pred_{c}" for c in FAIR] + \
       [f"pct_{s}" for s in avail]
O[keep].to_parquet(f"{out}/oos_anon.parquet")
pre24[["y", "method"] + [f"hold_{c}" for c in FAIR]].to_parquet(f"{out}/hold2024_anon.parquet")
log("done")
