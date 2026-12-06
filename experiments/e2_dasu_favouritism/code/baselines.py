"""E2 baselines: logistic regression and LightGBM on the tender feature matrix; tuned on 2022 validation.
Also a LightGBM fitted only on monitored tenders (secondary task: violation given monitored).
Usage: python baselines.py <feat_dir> <out_dir>"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP

from prep import CAT, GROUPS, load, numeric_matrix, onehot

FEAT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
X = load(FEAT)
P = X[X.split != ""].reset_index(drop=True)
tr, va, te = (P.split == "train").values, (P.split == "val").values, (P.split == "test").values
y = P.y.values.astype(int)
N, ncols = numeric_matrix(P, tr)
D, dcols = onehot(P, tr)
Z = np.hstack([N.values, D.values]).astype("float32")
print(f"population {len(P):,} train {tr.sum():,} val {va.sum():,} test {te.sum():,} feats {Z.shape[1]}", flush=True)
res = {"lr": [], "lgbm": [], "lgbm_monitored": []}

# ---- logistic regression (C grid)
best = None
for C in [0.1, 1.0, 10.0]:
    m = LogisticRegression(C=C, max_iter=400, solver="lbfgs").fit(Z[tr], y[tr])
    a = AP(y[va], m.predict_proba(Z[va])[:, 1])
    res["lr"].append({"C": C, "val_ap": a})
    print(f"LR C={C} val AP {a:.4f}", flush=True)
    if best is None or a > best[0]:
        best = (a, m)
lr = best[1]
s_lr = lr.predict_proba(Z)[:, 1]
coef = pd.Series(lr.coef_[0], index=ncols + dcols)

# ---- LightGBM random search with early stopping on val AP
L = P[[c for g in GROUPS.values() for c in g]].copy()
for c in CAT:
    L[c] = P[c].astype("category")
rng = np.random.default_rng(0)
best = None
for i in range(6):
    prm = {"objective": "binary", "learning_rate": 0.05, "num_leaves": int(rng.choice([31, 63, 127, 255])),
           "min_child_samples": int(rng.choice([50, 200, 500])), "feature_fraction": float(rng.choice([0.5, 0.7, 0.9])),
           "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": float(rng.choice([0, 1, 10])), "verbose": -1,
           "num_threads": 10, "seed": i, "metric": "average_precision"}
    dtr = lgb.Dataset(L[tr], y[tr]); dva = lgb.Dataset(L[va], y[va], reference=dtr)
    m = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    a = AP(y[va], m.predict(L[va], num_iteration=m.best_iteration))
    res["lgbm"].append({**{k: prm[k] for k in ["learning_rate", "num_leaves", "min_child_samples", "feature_fraction", "lambda_l2"]},
                        "best_iter": m.best_iteration, "val_ap": a})
    print(f"LGBM {i} {res['lgbm'][-1]}", flush=True)
    if best is None or a > best[0]:
        best = (a, m, prm)
gbm = best[1]
s_gbm = gbm.predict(L, num_iteration=gbm.best_iteration)
# SHAP-style attributions on validation (native TreeSHAP)
contrib = gbm.predict(L[va], num_iteration=gbm.best_iteration, pred_contrib=True)
shap_abs = pd.Series(np.abs(contrib[:, :-1]).mean(0), index=L.columns).sort_values(ascending=False)
gain = pd.Series(gbm.feature_importance("gain"), index=L.columns).sort_values(ascending=False)

# ---- secondary: violation given monitored (fit on monitored train tenders, best primary params)
mon = P.monitored.values == 1
prm = best[2]
dtr = lgb.Dataset(L[tr & mon], y[tr & mon]); dva = lgb.Dataset(L[va & mon], y[va & mon], reference=dtr)
mm = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
s_mon = mm.predict(L, num_iteration=mm.best_iteration)
res["lgbm_monitored"].append({"best_iter": mm.best_iteration, "val_ap": AP(y[va & mon], s_mon[va & mon])})

S = pd.DataFrame({"tid": P.tid.values, "split": P.split.values, "y": y, "monitored": P.monitored.values,
                  "buyer_cl": P.buyer_cl.values, "lr": s_lr, "lgbm": s_gbm, "lgbm_mon": s_mon})
S.to_parquet(f"{OUT}/scores_baselines.parquet")
json.dump({"search": res, "lr_coef": coef.sort_values(key=abs, ascending=False).head(40).to_dict(),
           "lgbm_shap_val": shap_abs.to_dict(), "lgbm_gain": gain.to_dict(), "lgbm_best": {k: v for k, v in best[2].items()},
           "minutes": (time.time() - t0) / 60}, open(f"{OUT}/baselines.json", "w"), indent=1, default=float)
print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)
