"""E4: set Transformer over the bids of a lot (attention bias from pairwise bidder history/identity) vs LightGBM / LR.

Usage: python train.py <feat_dir> <out_dir> [stage]
  stage: prep | baselines | grid | final | all
Split by lot event date: train 2018-2020, val 2021, test 2022-2023; 2024-2026 lots are scored (descriptive only).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

FEAT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
STAGE = sys.argv[3] if len(sys.argv) > 3 else "all"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
KINDS = ["address", "email", "file", "file_tender", "person", "phone"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {m}", flush=True)


def split_of(year):
    return np.select([year <= 2020, year == 2021, year <= 2023], ["train", "val", "test"], "late")


# ============================================================ prep
def _num(df):
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype("float64")
    return df


def prep():
    lots = _num(pd.read_parquet(FEAT / "lots.parquet"))
    lots["nb"] = lots.nb.astype(int)
    lots["y"] = lots.y.astype(int)
    lots["d"] = pd.to_datetime(lots.d)
    lots = lots.sort_values(["nb", "d", "lot"]).reset_index(drop=True)
    lots["li"] = np.arange(len(lots))
    lots["year"] = lots.d.dt.year
    lots["split"] = split_of(lots.year.to_numpy())
    tok = _num(pd.read_parquet(FEAT / "tokens.parquet"))
    tok = tok.merge(lots[["lot", "li", "nb"]], on="lot")
    tok["rk"] = tok.price_rank.fillna(999)
    tok = tok.sort_values(["li", "rk", "edrpou"]).reset_index(drop=True)
    tok["pos"] = tok.groupby("li").cumcount()
    tok["nb"] = tok.nb.astype(int)
    assert (tok.groupby("li").size().to_numpy() == lots.nb.to_numpy()).all()
    pairs = _num(pd.read_parquet(FEAT / "pairs.parquet"))
    key = tok[["lot", "edrpou", "pos", "li"]]
    pairs = pairs.merge(key.rename(columns={"edrpou": "a", "pos": "i"}), on=["lot", "a"])
    pairs = pairs.merge(key[["lot", "edrpou", "pos"]].rename(columns={"edrpou": "bb", "pos": "j"}), on=["lot", "bb"])
    idc = [f"id_{k}" for k in KINDS]
    pairs["id_any"] = pairs[idc].max(axis=1)
    # directed copies for per-token aggregates
    da = pd.DataFrame({"li": pairs.li, "i": pairs.i, "co": pairs.h_co, "anyid": pairs.id_any})
    db = pd.DataFrame({"li": pairs.li, "i": pairs.j, "co": pairs.h_co, "anyid": pairs.id_any})
    dd = pd.concat([da, db])
    dd["cop"] = (dd.co > 0).astype(int)
    agg = dd.groupby(["li", "i"]).agg(co_sum=("co", "sum"), co_max=("co", "max"),
                                      co_n=("cop", "sum"), id_n=("anyid", "sum")).reset_index()
    tok = tok.merge(agg.rename(columns={"i": "pos"}), on=["li", "pos"], how="left")
    tok = tok.sort_values(["li", "pos"]).reset_index(drop=True)
    for col in ["co_sum", "co_max", "co_n", "id_n"]:
        tok[col] = tok[col].fillna(0)
    oth = (tok.nb - 1).clip(lower=1)
    l1 = np.log1p
    r2m = tok.rel_to_min.astype(float)
    r2e = tok.rel_to_estimate.astype(float)
    hb = tok.h_bids.clip(lower=1)
    scale = tok.scale.fillna("na")
    F = pd.DataFrame({
        "won": tok.won, "dq": tok.dq,
        "log_rel_min": np.log(r2m.clip(1e-3, 20)).fillna(0), "rel_min_na": r2m.isna().astype(int),
        "log_rel_est": np.log(r2e.clip(1e-3, 20)).fillna(0), "rel_est_na": r2e.isna().astype(int),
        "rank_frac": ((tok.price_rank - 1) / (tok.n_priced - 1).clip(lower=1)).fillna(0.5),
        "cheapest": (tok.price_rank == 1).astype(int),
        "log_amount": l1(tok.amount.clip(lower=0)).fillna(0), "log_docs": l1(tok.n_docs.fillna(0)),
        "same_region": tok.same_region.fillna(0),
        "sc_sme": (scale == "sme").astype(int), "sc_mid": (scale == "mid").astype(int),
        "sc_large": (scale == "large").astype(int),
        "h_bids": l1(tok.h_bids), "h_wins": l1(tok.h_wins), "h_winrate": tok.h_wins / hb, "h_dqrate": tok.h_dq / hb,
        "h_new": (tok.h_bids == 0).astype(int), "h_days": l1(tok.days_active.clip(lower=0)),
        "hb_bids": l1(tok.hb_bids), "hb_wins": l1(tok.hb_wins), "hb_winrate": tok.hb_wins / tok.hb_bids.clip(lower=1),
        "co_sum": l1(tok.co_sum), "co_max": l1(tok.co_max), "co_frac": tok.co_n / oth,
        "id_frac": tok.id_n / oth, "id_n": l1(tok.id_n),
    }).astype("float32")
    hist_cols = [c for c in F.columns if c.startswith(("h_", "hb_", "co_", "id_"))]
    tr = (lots.split.to_numpy()[tok.li.to_numpy()] == "train")
    mu, sd = F[tr].mean(), F[tr].std().replace(0, 1)
    Fz = ((F - mu) / sd).astype("float32")

    # lot context
    def l1s(x):
        return np.log1p(x.astype(float).clip(lower=0))
    scr = ["cv", "spread", "kurt", "skew", "sd_losers", "pct_diff", "rd", "any_dq", "winner_not_cheapest"]
    C = pd.DataFrame({"log_value": l1s(lots.lot_value).fillna(0), "log_nb": np.log(lots.nb)})
    for s in scr:
        v = lots[s].astype(float)
        lo, hi = v[lots.split == "train"].quantile([0.005, 0.995])
        C[s] = v.clip(lo, hi).fillna(0)
    C["screen_na"] = lots.cv.isna().astype(int)
    C = C.astype("float32")
    trl = lots.split == "train"
    cm, cs = C[trl].mean(), C[trl].std().replace(0, 1)
    Cz = ((C - cm) / cs).astype("float32")
    cats = {}
    for col in ["proc", "cpv2", "region"]:
        vc = lots.loc[trl, col].value_counts()
        vocab = {v: k + 1 for k, v in enumerate(vc[vc >= 50].index)}
        cats[col] = lots[col].map(vocab).fillna(0).astype(int).to_numpy()

    # pair features (directed) -> dense per nb-group
    pf_names = ["co", "w_ij", "w_ji"] + idc + ["id_any", "self"]
    P = np.zeros((len(pairs), len(pf_names) - 1), np.float32)
    P[:, 0] = np.log1p(pairs.h_co)
    P[:, 1] = np.log1p(pairs.h_wa)
    P[:, 2] = np.log1p(pairs.h_wb)
    P[:, 3:9] = pairs[idc].to_numpy()
    P[:, 9] = pairs.id_any
    Pr = P.copy()
    Pr[:, 1], Pr[:, 2] = P[:, 2], P[:, 1]
    li_p, i_p, j_p = (pairs[c].to_numpy().astype(np.int64) for c in ("li", "i", "j"))
    offs = np.r_[0, np.cumsum(lots.nb.to_numpy())]
    Xall = Fz.to_numpy()
    groups = {}
    nbs = lots.nb.to_numpy()
    for nb in np.unique(nbs):
        L = np.flatnonzero(nbs == nb)
        row = np.full(len(lots), -1)
        row[L] = np.arange(len(L))
        X = Xall[(offs[L][:, None] + np.arange(nb)).ravel()].reshape(len(L), nb, -1)
        PP = np.zeros((len(L), nb, nb, len(pf_names)), np.float16)
        m = row[li_p] >= 0
        r = row[li_p[m]]
        PP[r, i_p[m], j_p[m], :-1] = P[m]
        PP[r, j_p[m], i_p[m], :-1] = Pr[m]
        PP[:, np.arange(nb), np.arange(nb), -1] = 1
        groups[int(nb)] = dict(L=L, X=X.astype(np.float16), P=PP)
    log(f"groups built: {len(groups)}; token feats {Xall.shape[1]}; pair feats {len(pf_names)}")

    # lot-level table for the baselines: context + screens + aggregated bidder features
    tok_li = tok.li.to_numpy()
    T = pd.concat([tok[["li"]], F], axis=1)
    g = T.groupby("li")
    allc = list(F.columns)
    A = pd.concat([g[allc].mean().add_suffix("_mean"), g[allc].max().add_suffix("_max"),
                   g[allc].min().add_suffix("_min"), g[allc].std().add_suffix("_std")], axis=1)
    # winner's history
    W = T[tok.won.to_numpy() == 1].groupby("li")[["h_bids", "h_winrate", "hb_bids", "hb_winrate", "co_sum"]].max()
    A = A.join(W.add_prefix("winner_"), how="left")
    pg = pairs.groupby("li")
    PA = pd.DataFrame({"pair_co_max": pg.h_co.max(), "pair_co_mean": np.log1p(pg.h_co.mean()),
                       "pair_co_frac": (pairs.h_co > 0).groupby(pairs.li).mean(),
                       "pair_rot_frac": ((pairs.h_wa > 0) & (pairs.h_wb > 0)).groupby(pairs.li).mean()})
    PA["pair_co_max"] = np.log1p(PA.pair_co_max)
    for k in idc + ["id_any"]:
        PA[f"pair_{k}_frac"] = pg[k].mean()
    A = A.join(PA, how="left")
    A = A.reindex(np.arange(len(lots)))
    base = pd.concat([lots[["li", "lot", "year", "split", "y", "buyer", "nb"]], C, A.reset_index(drop=True)], axis=1)
    base["proc"], base["cpv2"], base["region"] = cats["proc"], cats["cpv2"], cats["region"]
    base.to_parquet(OUT / "lot_table.parquet")
    del tok_li
    np.savez(OUT / "meta.npz", Cz=Cz.to_numpy(), proc=cats["proc"], cpv2=cats["cpv2"], region=cats["region"],
             y=lots.y.to_numpy(), split=lots.split.to_numpy().astype(str), buyer=lots.buyer.fillna("na").to_numpy().astype(str),
             year=lots.year.to_numpy(), tok_names=np.array(list(F.columns)), pf_names=np.array(pf_names),
             hist_cols=np.array(hist_cols))
    import pickle
    with open(OUT / "groups.pkl", "wb") as f:
        pickle.dump(groups, f, protocol=4)
    log(f"prep done; lots {len(lots)}")


# ============================================================ metrics
def ap(y, s):
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o], s[o]
    tp = np.cumsum(ys)
    P = tp[-1]
    if P == 0:
        return np.nan
    idx = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    tps = tp[idx]
    return float(np.sum(np.diff(np.r_[0.0, tps / P]) * (tps / (idx + 1))))


def draws(cl, B, seed):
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


def summary(y, s):
    from sklearn.metrics import roc_auc_score
    o = np.argsort(-s, kind="stable")
    out = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()), "pr_auc": ap(y, s),
           "roc_auc": float(roc_auc_score(y, s))}
    out["lift_pr_auc"] = out["pr_auc"] / out["base_rate"]
    for k in (50, 100, 250, 500, 1000):
        out[f"p@{k}"] = float(y[o[:k]].mean())
    for f in (0.01, 0.05):
        k = max(1, int(round(f * len(y))))
        out[f"recall@{int(f * 100)}%"] = float(y[o[:k]].sum() / max(y.sum(), 1))
    return out


# ============================================================ baselines
def baselines():
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    T = pd.read_parquet(OUT / "lot_table.parquet")
    drop = ["li", "lot", "year", "split", "y", "buyer"]
    feats = [c for c in T.columns if c not in drop]
    screens = ["log_nb", "cv", "spread", "pct_diff", "rd", "kurt", "skew", "sd_losers", "any_dq", "winner_not_cheapest",
               "screen_na"]
    tr, va = T.split == "train", T.split == "val"
    res, scores = {}, {}
    for name, cols in [("lgbm_full", feats), ("lgbm_screens", screens)]:
        best = None
        for nl, mcs in ((15, 200), (63, 400)):
            if True:
                p = dict(objective="binary", learning_rate=0.06, num_leaves=nl, min_child_samples=mcs,
                         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                         num_threads=6, seed=0)
                cat = [c for c in ("proc", "cpv2", "region") if c in cols]
                dtr = lgb.Dataset(T.loc[tr, cols], T.y[tr], categorical_feature=cat or "auto")
                dva = lgb.Dataset(T.loc[va, cols], T.y[va], reference=dtr)
                p["metric"] = "average_precision"
                m = lgb.train(p, dtr, 1200, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False),
                                                                           lgb.log_evaluation(100)])
                v = ap(T.y[va].to_numpy(), m.predict(T.loc[va, cols], num_iteration=m.best_iteration))
                log(f"{name} nl={nl} mcs={mcs} it={m.best_iteration} val AP={v:.4f}")
                if best is None or v > best[0]:
                    best = (v, m, dict(num_leaves=nl, min_child_samples=mcs, iters=m.best_iteration))
        res[name] = {"val_pr_auc": best[0], "params": best[2], "n_features": len(cols)}
        scores[name] = best[1].predict(T[cols], num_iteration=best[1].best_iteration)
        if name == "lgbm_full":
            imp = pd.Series(best[1].feature_importance("gain"), index=cols).sort_values(ascending=False)
            imp.to_csv(OUT / "lgbm_importance.csv")
    num = [c for c in feats if c not in ("proc", "cpv2", "region")]
    for name, cols in [("logreg_full", num), ("logreg_screens", screens)]:
        X = T[cols].fillna(0).to_numpy()
        if name == "logreg_full":
            oh = pd.get_dummies(T.proc.astype(str), prefix="proc").to_numpy(float)
            X = np.c_[X, oh]
        sc = StandardScaler().fit(X[tr])
        Xs = sc.transform(X)
        best = None
        for Cc in (0.01, 0.1, 1.0):
            m = LogisticRegression(C=Cc, max_iter=2000).fit(Xs[tr], T.y[tr])
            v = ap(T.y[va].to_numpy(), m.decision_function(Xs[va]))
            log(f"{name} C={Cc} val AP={v:.4f}")
            if best is None or v > best[0]:
                best = (v, m, Cc)
        res[name] = {"val_pr_auc": best[0], "params": {"C": best[2]}, "n_features": X.shape[1]}
        scores[name] = best[1].decision_function(Xs)
    S = T[["lot", "year", "split", "y", "buyer"]].copy()
    for k, v in scores.items():
        S[k] = v
    S.to_parquet(OUT / "scores_baselines.parquet")
    json.dump(res, open(OUT / "baselines_val.json", "w"), indent=1)
    log(f"baselines done {res}")


# ============================================================ transformer
def load_groups():
    import pickle
    with open(OUT / "groups.pkl", "rb") as f:
        return pickle.load(f)


def make_model(nf, npf, nctx, ncat, d=64, layers=2, heads=4, drop=0.1, use_bias=True):
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
            s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
            s.dr = nn.Dropout(drop)

        def forward(s, x, bias):
            B, L, _ = x.shape
            q, k, v = s.qkv(s.ln1(x)).view(B, L, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
            a = (q @ k.transpose(-1, -2)) / math.sqrt(d // heads) + bias
            a = a.softmax(-1)
            s.last_attn = a.detach()
            h = (a @ v).transpose(1, 2).reshape(B, L, d)
            x = x + s.dr(s.o(h))
            return x + s.dr(s.ff(s.ln2(x)))

    class SetTx(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d))
            s.pb = nn.Sequential(nn.Linear(npf, 32), nn.GELU(), nn.Linear(32, heads * layers))
            s.blocks = nn.ModuleList([Block() for _ in range(layers)])
            s.lnp = nn.LayerNorm(d)
            s.seed = nn.Parameter(torch.randn(d) / math.sqrt(d))
            s.kp = nn.Linear(d, d)
            s.ctx = nn.Linear(nctx, d)
            s.emb = nn.ModuleList([nn.Embedding(n + 1, d) for n in ncat])
            s.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 1))

        def forward(s, X, P, C, K):
            B, L, _ = X.shape
            x = s.inp(X)
            if use_bias:
                bias = s.pb(P).view(B, L, L, layers, heads).permute(3, 0, 4, 1, 2)
            else:
                bias = torch.zeros(layers, B, 1, 1, 1, device=X.device)
            for li, blk in enumerate(s.blocks):
                x = blk(x, bias[li])
            h = s.lnp(x)
            w = (s.kp(h) @ s.seed / math.sqrt(d)).softmax(-1)          # attention pooling (one seed, PMA-style)
            s.pool_w = w.detach()
            pooled = (w.unsqueeze(-1) * h).sum(1)
            mx = h.max(1).values
            c = s.ctx(C) + sum(e(K[:, i]) for i, e in enumerate(s.emb))
            return s.head(torch.cat([pooled, mx, c], -1)).squeeze(-1)

    return SetTx()


class Data:
    def __init__(self, groups, meta, dev, mask_hist=None):
        import torch
        self.dev = dev
        self.meta = meta
        self.g = {}
        for nb, G in groups.items():
            X = torch.tensor(G["X"], device=dev)
            if mask_hist is not None:
                X[..., mask_hist] = 0
            self.g[nb] = dict(L=G["L"], X=X, P=torch.tensor(G["P"], device=dev))
        self.C = torch.tensor(meta["Cz"], device=dev)
        self.K = torch.tensor(np.c_[meta["proc"], meta["cpv2"], meta["region"]], device=dev)
        self.y = torch.tensor(meta["y"].astype(np.float32), device=dev)

    def batches(self, mask_rows, bs, shuffle, rng=None, zero_pairs=False):
        import torch
        out = []
        for nb, G in self.g.items():
            sel = np.flatnonzero(mask_rows[G["L"]])
            if shuffle:
                rng.shuffle(sel)
            b = max(16, bs * 8 // max(nb, 8)) if nb > 8 else bs
            for s in range(0, len(sel), b):
                out.append((nb, sel[s:s + b]))
        if shuffle:
            rng.shuffle(out)
        for nb, sel in out:
            G = self.g[nb]
            it = torch.tensor(sel, device=self.dev)
            li = torch.tensor(G["L"][sel], device=self.dev)
            P = G["P"][it].float()
            if zero_pairs:
                P = torch.zeros_like(P)
            yield li, G["X"][it].float(), P, self.C[li], self.K[li], self.y[li]


def run_tx(cfg, data, meta, seed, max_epochs=12, patience=3, tag=""):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    split = meta["split"]
    tr, va = split == "train", split == "val"
    nf = data.g[2]["X"].shape[-1]
    npf = data.g[2]["P"].shape[-1]
    model = make_model(nf, npf, meta["Cz"].shape[1], [int(meta[k].max()) for k in ("proc", "cpv2", "region")],
                       d=cfg["d"], layers=cfg["layers"], drop=cfg["drop"], use_bias=cfg.get("bias", True)).to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4))
    nsteps = max_epochs * sum(1 for _ in data.batches(tr, cfg["bs"], False))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=nsteps + 10, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg.get("pw", 1.0), device=data.dev))
    best, best_state, bad, hist = -1, None, 0, []
    yv = meta["y"][va]
    for ep in range(max_epochs):
        model.train()
        t = time.time()
        tot, n = 0.0, 0
        for li, X, P, C, K, y in data.batches(tr, cfg["bs"], True, rng):
            loss = lossf(model(X, P, C, K), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        sv = predict(model, data, va)[va]
        v = ap(yv, sv)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_ap": v, "sec": time.time() - t})
        log(f"{tag} ep{ep} loss={tot / n:.4f} valAP={v:.4f} ({time.time() - t:.0f}s)")
        if v > best:
            best, bad = v, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, hist


def predict(model, data, rows, zero_pairs=False):
    import torch
    out = np.full(len(rows), np.nan, np.float32)
    model.eval()
    with torch.no_grad():
        for li, X, P, C, K, y in data.batches(rows, 2048, False, zero_pairs=zero_pairs):
            out[li.cpu().numpy()] = model(X, P, C, K).float().cpu().numpy()
    return out


def setup():
    import torch
    meta = dict(np.load(OUT / "meta.npz", allow_pickle=True))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return meta, dev


def grid():
    import itertools
    meta, dev = setup()
    groups = load_groups()
    data = Data(groups, meta, dev)
    results = []
    space = list(itertools.product([64, 128], [2, 3], [1e-3, 3e-4]))
    for d, L, lr in space:
        cfg = dict(d=d, layers=L, lr=lr, drop=0.1, bs=512)
        _, v, hist = run_tx(cfg, data, meta, seed=0, tag=f"d{d}L{L}lr{lr}")
        results.append({"cfg": cfg, "val_ap": v, "epochs": len(hist), "hist": hist})
        json.dump(results, open(OUT / "grid.json", "w"), indent=1)
    log("grid done")


def final():
    import torch
    meta, dev = setup()
    groups = load_groups()
    grid_res = json.load(open(OUT / "grid.json"))
    best = max(grid_res, key=lambda r: r["val_ap"])
    cfg = best["cfg"]
    log(f"best cfg {cfg} valAP {best['val_ap']:.4f}")
    split = meta["split"]
    allrows = np.ones(len(split), bool)
    tok_names = list(meta["tok_names"])
    hist_idx = [tok_names.index(c) for c in meta["hist_cols"]]
    variants = {"settx": (dict(cfg), None, False, 3), "settx_nobias": (dict(cfg, bias=False), None, True, 2),
                "settx_bidonly": (dict(cfg, bias=False), hist_idx, True, 2)}
    S = pd.DataFrame({"li": np.arange(len(split)), "split": split, "y": meta["y"], "year": meta["year"]})
    info = {"best_cfg": cfg, "grid": [{k: r[k] for k in ("cfg", "val_ap", "epochs")} for r in grid_res], "variants": {}}
    for name, (c, mask, zp, nseeds) in variants.items():
        data = Data(groups, meta, dev, mask_hist=mask)
        preds, vals = [], []
        for sd in range(nseeds):
            # variant data feed: zero pairs => no pairwise information reaches attention
            m, v, hist = run_tx(c, data, meta, seed=100 + sd, tag=f"{name}/s{sd}")
            p = predict(m, data, allrows, zero_pairs=zp)
            preds.append(p)
            vals.append(v)
            if name == "settx" and sd == 0:
                torch.save(m.state_dict(), OUT / "settx_s0.pt")
                dump_attention(m, data, meta, p)
        S[name] = np.mean(preds, 0)
        va = split == "val"
        info["variants"][name] = {"seed_val_ap": vals, "ens_val_ap": ap(meta["y"][va], S[name].to_numpy()[va])}
        log(f"{name}: {info['variants'][name]}")
        del data
        torch.cuda.empty_cache()
    S.to_parquet(OUT / "scores_settx.parquet")
    json.dump(info, open(OUT / "settx_info.json", "w"), indent=1)
    log("final done")


def dump_attention(model, data, meta, p):
    """Attention for the top-ranked TEST lots (positions anonymised; no identifiers stored)."""
    import torch
    split = meta["split"]
    te = np.flatnonzero(split == "test")
    top = te[np.argsort(-p[te])[:30]]
    out = []
    lookup = {}
    for nb, G in data.g.items():
        pos = np.searchsorted(G["L"], top)
        ok = (pos < len(G["L"])) & (G["L"][np.minimum(pos, len(G["L"]) - 1)] == top)
        for t, ps in zip(top[ok], pos[ok]):
            lookup[t] = (nb, ps)
    model.eval()
    tok_names = list(meta["tok_names"])
    for t in top:
        nb, ps = lookup[t]
        G = data.g[nb]
        it = torch.tensor([ps], device=data.dev)
        li = torch.tensor([t], device=data.dev)
        with torch.no_grad():
            model(G["X"][it].float(), G["P"][it].float(), data.C[li], data.K[li])
        out.append({"li": int(t), "y": int(meta["y"][t]), "score": float(p[t]), "nb": int(nb),
                    "attn_last": model.blocks[-1].last_attn[0].mean(0).cpu().numpy().tolist(),
                    "attn_first": model.blocks[0].last_attn[0].mean(0).cpu().numpy().tolist(),
                    "pool_w": model.pool_w[0].cpu().numpy().tolist(),
                    "pairs": G["P"][ps].float().cpu().numpy().tolist(),
                    "tokens_z": G["X"][ps].float().cpu().numpy().tolist()})
    json.dump({"tok_names": tok_names, "pf_names": list(meta["pf_names"]), "lots": out}, open(OUT / "attention_top.json", "w"))


def lgbm_more():
    """Second LightGBM round (the first grid was still improving at its 1200-round cap): bigger trees, more rounds.
    Selection stays on validation AP; replaces lgbm_full only if validation improves."""
    import lightgbm as lgb
    T = pd.read_parquet(OUT / "lot_table.parquet")
    feats = [c for c in T.columns if c not in ["li", "lot", "year", "split", "y", "buyer"]]
    tr, va = T.split == "train", T.split == "val"
    res = json.load(open(OUT / "baselines_val.json"))
    S = pd.read_parquet(OUT / "scores_baselines.parquet")
    extra = []
    for nl, mcs, lr in ((127, 200, 0.1), (255, 100, 0.1)):
        p = dict(objective="binary", learning_rate=lr, num_leaves=nl, min_child_samples=mcs, feature_fraction=0.7,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=6, seed=0,
                 metric="average_precision")
        dtr = lgb.Dataset(T.loc[tr, feats], T.y[tr], categorical_feature=["proc", "cpv2", "region"])
        dva = lgb.Dataset(T.loc[va, feats], T.y[va], reference=dtr)
        m = lgb.train(p, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False),
                                                                 lgb.log_evaluation(100)])
        v = ap(T.y[va].to_numpy(), m.predict(T.loc[va, feats], num_iteration=m.best_iteration))
        log(f"lgbm_more nl={nl} mcs={mcs} lr={lr} it={m.best_iteration} val AP={v:.4f}")
        extra.append({"num_leaves": nl, "min_child_samples": mcs, "lr": lr, "iters": m.best_iteration, "val_pr_auc": v})
        if v > res["lgbm_full"]["val_pr_auc"]:
            res["lgbm_full"] = {"val_pr_auc": v, "params": extra[-1], "n_features": len(feats)}
            S["lgbm_full"] = m.predict(T[feats], num_iteration=m.best_iteration)
            pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False).to_csv(
                OUT / "lgbm_importance.csv")
    res["lgbm_full_extra_grid"] = extra
    S.to_parquet(OUT / "scores_baselines.parquet")
    json.dump(res, open(OUT / "baselines_val.json", "w"), indent=1)
    log(f"lgbm_more done {res['lgbm_full']}")


if __name__ == "__main__":
    if STAGE in ("prep", "all"):
        prep()
    if STAGE in ("baselines", "all"):
        baselines()
    if STAGE in ("grid", "all"):
        grid()
    if STAGE in ("final", "all"):
        final()
    if STAGE == "lgbm_more":
        lgbm_more()
