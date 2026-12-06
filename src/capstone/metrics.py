"""Ranking metrics for a rare outcome, with cartel-clustered bootstrap inference."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def ap(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (PR-AUC), sklearn tie handling."""
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    P = tp[-1]
    if P == 0:
        return np.nan
    idx = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    tps = tp[idx]
    return float(np.sum(np.diff(np.r_[0.0, tps / P]) * (tps / (idx + 1))))


def p_at(y, s, k):
    return float(y[np.argsort(-s, kind="stable")[:k]].mean())


def recall_at_frac(y, s, f):
    k = max(1, int(round(f * len(y))))
    return float(y[np.argsort(-s, kind="stable")[:k]].sum() / max(y.sum(), 1))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def summary(y, s, ks=(50, 100, 250, 500, 1000), fracs=(0.01, 0.05)) -> dict:
    base = float(y.mean())
    out = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": base, "pr_auc": ap(y, s),
           "roc_auc": float(roc_auc_score(y, s))}
    out["lift_pr_auc"] = out["pr_auc"] / base
    for k in ks:
        out[f"p@{k}"] = p_at(y, s, k)
        out[f"lift@{k}"] = out[f"p@{k}"] / base
    for f in fracs:
        out[f"recall@{int(f * 100)}%"] = recall_at_frac(y, s, f)
    return out


def draws(cl: np.ndarray, B: int, seed: int) -> list[np.ndarray]:
    """Cluster bootstrap index sets: resample clusters (co-defendant components / single firms)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(cl, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    sizes = np.bincount(inv)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        ln = sizes[pick]
        off = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)
        out.append(order[np.repeat(starts[pick], ln) + off])
    return out


def boot_metric(y, s, ds, fn) -> np.ndarray:
    """Bootstrap distribution of a metric. `ds` is either a list of index arrays or a (B, n) weight matrix
    (counts of each row in each cluster-bootstrap draw). With weights, PR-AUC and precision@k are computed
    from ONE sort of the scores (weighted cumulative sums), which is exact up to the ordering of tied scores."""
    if isinstance(ds, np.ndarray) and ds.ndim == 2:
        if len(ds) > 250:
            return np.concatenate([boot_metric(y, s, ds[i:i + 250], fn) for i in range(0, len(ds), 250)])
        kind = getattr(fn, "_boot", None)
        o = np.argsort(-s, kind="stable")
        W, yo = ds[:, o], y[o]
        tp = np.cumsum(W * yo, axis=1)
        cnt = np.cumsum(W, axis=1)
        P = tp[:, -1]
        if kind == "ap":
            prec = tp / np.maximum(cnt, 1)
            dr = (W * yo) / np.maximum(P[:, None], 1)
            return (prec * dr).sum(1)
        if kind and kind.startswith("p@"):
            k = int(kind[2:])
            idx = np.argmax(cnt >= k, axis=1)
            return tp[np.arange(len(idx)), idx] / cnt[np.arange(len(idx)), idx]
        raise ValueError("weighted bootstrap needs a tagged metric")
    return np.array([fn(y[i], s[i]) for i in ds])


def weights(cl: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Cluster-bootstrap draws as a (B, n) matrix of row multiplicities (resample clusters with replacement)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(cl, return_inverse=True)
    W = np.empty((B, len(cl)), np.float32)
    for b in range(B):
        c = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        W[b] = c[inv]
    return W


def tag(fn, name):
    fn._boot = name
    return fn


def ci(v) -> tuple[float, float]:
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj
