"""
E6 non-deep PU baseline: PU-bagging (Mordelet & Vert 2014) with LightGBM.

Each of 15 bags trains positives (labelled firms) against a random subsample of K unlabelled firms
(K = ratio x n_positives, drawn without replacement), so labelled-but-unknown positives hidden among the
unlabelled firms are diluted across bags. The score is the mean bag prediction (logit average).
Protocol as the capstone LightGBM (B5): dev fit on 2018-2020, choose (ratio, num_leaves, rounds) on 2022
validation PR-AUC, refit on 2018-2022 with rounds scaled by panel size, score 2024 test.
Scores are saved in population order (no identifiers).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from capstone.common import FINAL, SEED, TEST, TRAIN, VAL, log  # noqa: E402
from capstone.data import ALL, panel, population  # noqa: E402
from capstone.metrics import ap  # noqa: E402

N_BAGS = 15
RATIOS = (1, 3, 10)
LEAVES = (7, 31)
BASE = dict(objective="binary", learning_rate=0.02, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=1.0, min_child_samples=50, verbosity=-1, num_threads=8)
PATIENCE = 300


def bags(y: np.ndarray, ratio: int, seed: int):
    rng = np.random.default_rng(seed)
    P, U = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for b in range(N_BAGS):
        yield np.r_[P, rng.choice(U, min(len(U), ratio * len(P)), replace=False)]


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    t0 = time.time()
    tr, va, fi, te = panel(TRAIN), population(VAL), panel(FINAL), population(TEST)
    Xtr, ytr, Xva, yva = tr[ALL], tr.y.to_numpy(), va[ALL], va.y.to_numpy()
    res = []
    for ratio in RATIOS:
        for nl in LEAVES:
            p = BASE | {"num_leaves": nl}
            # rounds: early-stopped on validation per bag; the ensemble then uses the median best round
            rounds, vs = [], []
            for b, idx in enumerate(bags(ytr, ratio, SEED)):
                m = lgb.train(p | {"seed": SEED + b, "metric": "average_precision"},
                              lgb.Dataset(Xtr.iloc[idx], ytr[idx]), 3000,
                              valid_sets=[lgb.Dataset(Xva, yva)],
                              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
                rounds.append(m.best_iteration)
                vs.append(logit(m.predict(Xva, num_iteration=m.best_iteration)))
            sv = np.mean(vs, 0)
            r = {"ratio": ratio, "num_leaves": nl, "val_ap": ap(yva, sv), "rounds_median": int(np.median(rounds)),
                 "rounds": rounds}
            res.append(r)
            log(f"  PU-bagging ratio {ratio:2d} leaves {nl:2d}: val AP {r['val_ap']:.4f} (median rounds {r['rounds_median']})")
    best = max(res, key=lambda r: r["val_ap"])
    p = BASE | {"num_leaves": best["num_leaves"]}

    def ensemble(X, y, rounds, Xs, seed0):
        outs = [[] for _ in Xs]
        for b, idx in enumerate(bags(y, best["ratio"], seed0)):
            m = lgb.train(p | {"seed": seed0 + b}, lgb.Dataset(X.iloc[idx], y[idx]), max(1, rounds))
            for o, Z in zip(outs, Xs):
                o.append(logit(m.predict(Z)))
        return [np.mean(o, 0) for o in outs]

    # dev ensemble at the fixed median round count (val + testdev scores), then final refit on 2018-2022
    sv, std = ensemble(Xtr, ytr, best["rounds_median"], [Xva, te[ALL]], SEED)
    rounds_f = int(best["rounds_median"] * len(fi) / len(tr))
    (st,) = ensemble(fi[ALL], fi.y.to_numpy(), rounds_f, [te[ALL]], SEED + 1000)
    out = HERE / "scores"
    np.save(out / "val__lgb_pubag.npy", sv.astype(np.float32))
    np.save(out / "testdev__lgb_pubag.npy", std.astype(np.float32))
    np.save(out / "test__lgb_pubag.npy", st.astype(np.float32))
    info = {"grid": res, "best": {k: best[k] for k in ("ratio", "num_leaves", "rounds_median", "val_ap")},
            "val_ap_fixed_rounds": ap(yva, sv), "final_rounds": rounds_f, "n_bags": N_BAGS,
            "minutes": round((time.time() - t0) / 60, 1)}
    (HERE / "logs" / "pu_bagging.json").write_text(json.dumps(info, indent=1))
    log(f"PU-bagging done: best {info['best']} -> val AP at fixed rounds {info['val_ap_fixed_rounds']:.4f}")


if __name__ == "__main__":
    main()
