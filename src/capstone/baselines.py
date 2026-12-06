"""
Stage `baselines`: traditional (non-deep) benchmark models.

Protocol, identical for every model (and for the deep models in `tune`/`final`):
  1. development fit on the TRAIN origins (2018-2020), hyper-parameters chosen on VALIDATION (2022) PR-AUC;
  2. refit with the chosen setting on the FINAL panel (2018-2022);
  3. score the locked TEST origin (2024) once. The dev model also scores TEST (for calibration and the
     "does refitting on recent data help" check).

Models
  B0  Activity-only logistic regression   - the exposure/size confound (big bidders get investigated)
  B1  Logistic regression (all features)  - the required traditional benchmark
  B2  Gaussian naive Bayes                - the classic probabilistic baseline
  B3  Red-flag index                      - no learning: mean percentile of screens, signs from train
  B4  Random forest
  B5  LightGBM (gradient-boosted trees)   - the strongest non-deep tabular benchmark
  B6  LightGBM without identity evidence  - ablation
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from .common import FINAL, MOD, SCO, SEED, TAB, TEST, TRAIN, VAL, log, update_metrics
from .data import ACTIVITY, ALL, IDENTITY, NO_IDENTITY, OUTCOME, PRICE, Preprocessor, panel, population
from .metrics import ap

LGB_GRID = [dict(num_leaves=nl, min_child_samples=mcs, learning_rate=0.02, feature_fraction=0.5,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=l2)
            for nl in (7, 15, 31, 63) for mcs in (50, 200) for l2 in (1.0, 10.0)]
# validation AP is flat between ~25 and ~300 trees and then declines (temporal drift); a long patience
# stops early-stopping from locking onto a noisy early peak
PATIENCE = 300
FLAGS = PRICE + OUTCOME + IDENTITY


def save(split: str, model: str, df: pd.DataFrame, score) -> None:
    pd.DataFrame({"edrpou": df.edrpou.to_numpy(), "score": np.asarray(score, float)}).to_parquet(
        SCO / f"{split}__{model}.parquet", index=False)


def _lr(tr, va, cols, grid=(0.001, 0.01, 0.1, 1.0)):
    pre = Preprocessor().fit(tr, cols)
    Xtr, Xva = pre.transform(tr), pre.transform(va)
    res = []
    for C in grid:
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        m.fit(Xtr, tr.y)
        res.append({"C": C, "val_ap": ap(va.y.to_numpy(), m.decision_function(Xva)), "model": m})
    best = max(res, key=lambda r: r["val_ap"])
    return best, pre, [{k: v for k, v in r.items() if k != "model"} for r in res]


def _redflag_signs(tr):
    return {c: float(np.sign(spearmanr(tr[c], tr.y, nan_policy="omit").statistic or 0)) for c in FLAGS}


def _redflag(df, signs):
    r = [df[c].rank(pct=True).fillna(0.5) * s + (1 - s) / 2 for c, s in signs.items() if s != 0]
    return np.mean(r, 0)


def _lgb_fit(X, y, Xv, yv, params, seed, rounds=None):
    p = {"objective": "binary", "metric": "average_precision", "verbosity": -1, "seed": seed, "num_threads": 8,
         **params}
    if rounds is None:
        m = lgb.train(p, lgb.Dataset(X, y), 3000, valid_sets=[lgb.Dataset(Xv, yv)],
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    else:
        m = lgb.train(p, lgb.Dataset(X, y), rounds)
    return m


def run() -> None:
    tr, va, fi, te = panel(TRAIN), population(VAL), panel(FINAL), population(TEST)
    log(f"train {len(tr):,} ({int(tr.y.sum())} pos) | val {len(va):,} ({int(va.y.sum())}) | "
        f"final-fit {len(fi):,} ({int(fi.y.sum())}) | test {len(te):,} (labels not read here)")
    info = {}
    yv = va.y.to_numpy()

    # B0, B1: logistic regression
    for name, cols in (("B0_activity_lr", ACTIVITY), ("B1_logreg", ALL)):
        best, pre, grid = _lr(tr, va, cols)
        save("val", name, va, best["model"].decision_function(pre.transform(va)))
        save("testdev", name, te, best["model"].decision_function(pre.transform(te)))
        pre_f = Preprocessor().fit(fi, cols)
        mf = LogisticRegression(C=best["C"], max_iter=3000, class_weight="balanced").fit(pre_f.transform(fi), fi.y)
        save("test", name, te, mf.decision_function(pre_f.transform(te)))
        info[name] = {"C": best["C"], "val_ap": best["val_ap"], "grid": grid}
        log(f"  {name:22s} C={best['C']}  val AP {best['val_ap']:.4f}")
        if name == "B1_logreg":
            coef = pd.DataFrame({"feature": pre_f.names, "coef_per_sd": mf.coef_[0],
                                 "odds_ratio_per_sd": np.exp(mf.coef_[0])})
            coef.to_csv(TAB / "lr_coefficients.csv", index=False)

    # B2: naive Bayes
    pre = Preprocessor().fit(tr, ALL)
    nb = GaussianNB().fit(pre.transform(tr), tr.y)
    lp = lambda m, X: m.predict_log_proba(X)[:, 1] - m.predict_log_proba(X)[:, 0]
    save("val", "B2_naive_bayes", va, lp(nb, pre.transform(va)))
    save("testdev", "B2_naive_bayes", te, lp(nb, pre.transform(te)))
    pre_f = Preprocessor().fit(fi, ALL)
    nbf = GaussianNB().fit(pre_f.transform(fi), fi.y)
    save("test", "B2_naive_bayes", te, lp(nbf, pre_f.transform(te)))
    info["B2_naive_bayes"] = {"val_ap": ap(yv, lp(nb, pre.transform(va)))}
    log(f"  B2_naive_bayes          val AP {info['B2_naive_bayes']['val_ap']:.4f}")

    # B3: red-flag index (orientation from the fitting data only)
    s_tr = _redflag_signs(tr)
    save("val", "B3_redflag", va, _redflag(va, s_tr))
    save("testdev", "B3_redflag", te, _redflag(te, s_tr))
    save("test", "B3_redflag", te, _redflag(te, _redflag_signs(fi)))
    info["B3_redflag"] = {"val_ap": ap(yv, _redflag(va, s_tr)), "signs": s_tr}
    log(f"  B3_redflag              val AP {info['B3_redflag']['val_ap']:.4f}")

    # B4: random forest (raw features, NaN -> -1 sentinel)
    Xtr, Xva, Xfi, Xte = (d[ALL].fillna(-1).to_numpy(np.float32) for d in (tr, va, fi, te))
    res = []
    for leaf in (20, 100):
        rf = RandomForestClassifier(400, min_samples_leaf=leaf, max_features="sqrt", n_jobs=8, random_state=SEED,
                                    class_weight="balanced_subsample").fit(Xtr, tr.y)
        res.append({"min_samples_leaf": leaf, "val_ap": ap(yv, rf.predict_proba(Xva)[:, 1]), "model": rf})
    best = max(res, key=lambda r: r["val_ap"])
    save("val", "B4_random_forest", va, best["model"].predict_proba(Xva)[:, 1])
    save("testdev", "B4_random_forest", te, best["model"].predict_proba(Xte)[:, 1])
    rf = RandomForestClassifier(400, min_samples_leaf=best["min_samples_leaf"], max_features="sqrt", n_jobs=8,
                                random_state=SEED, class_weight="balanced_subsample").fit(Xfi, fi.y)
    save("test", "B4_random_forest", te, rf.predict_proba(Xte)[:, 1])
    info["B4_random_forest"] = {"min_samples_leaf": best["min_samples_leaf"], "val_ap": best["val_ap"],
                                "grid": [{k: v for k, v in r.items() if k != "model"} for r in res]}
    log(f"  B4_random_forest        val AP {best['val_ap']:.4f}")

    # B5, B6: LightGBM (grid on validation; final refit with the early-stopped number of rounds)
    for name, cols in (("B5_lightgbm", ALL), ("B6_lightgbm_no_identity", NO_IDENTITY)):
        res = []
        for params in LGB_GRID:
            m = _lgb_fit(tr[cols], tr.y, va[cols], va.y, params, SEED)
            res.append({"params": params, "rounds": m.best_iteration,
                        "val_ap": ap(yv, m.predict(va[cols], num_iteration=m.best_iteration)), "model": m})
        best = max(res, key=lambda r: r["val_ap"])
        m = best["model"]
        save("val", name, va, m.predict(va[cols], num_iteration=m.best_iteration))
        save("testdev", name, te, m.predict(te[cols], num_iteration=m.best_iteration))
        # refit: 5 seeds, rounds scaled by the larger panel, averaged
        rounds = int(best["rounds"] * len(fi) / len(tr))
        preds = []
        for s in range(5):
            mf = _lgb_fit(fi[cols], fi.y, None, None, best["params"] | {"bagging_seed": s, "feature_fraction_seed": s},
                          SEED + s, rounds=rounds)
            preds.append(mf.predict(te[cols]))
            if s == 0:
                mf.save_model(str(MOD / f"{name}_final.txt"))
                pd.Series(mf.feature_importance("gain"), index=cols).sort_values(ascending=False) \
                    .to_csv(TAB / f"importance_{name}.csv", header=["gain"])
        save("test", name, te, np.mean(preds, 0))
        m.save_model(str(MOD / f"{name}_dev.txt"))
        info[name] = {"params": best["params"], "rounds": best["rounds"], "final_rounds": rounds, "val_ap": best["val_ap"],
                      "grid": [{"params": r["params"], "rounds": r["rounds"], "val_ap": r["val_ap"]} for r in res]}
        log(f"  {name:22s} val AP {best['val_ap']:.4f} ({best['rounds']} rounds; {best['params']})")
    pd.DataFrame([{"model": k, "val_ap": v["val_ap"]} for k, v in info.items()]).to_csv(TAB / "baselines_val.csv", index=False)
    update_metrics("baselines", info)
