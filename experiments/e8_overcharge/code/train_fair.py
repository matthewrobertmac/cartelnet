"""E8 step 1: fair-price models of y = log(winning bid / lot estimate).

Two feature sets:
  comp   : design covariates + number of bidders (competition held fixed)
  nocomp : design covariates only (competition is allowed to be part of the premium)
Two learners: entity-embedding MLP (GPU) and LightGBM.

Protocol: dev fit on lots dated 2016-2023, model selection / early stopping on the 2024 holdout;
refit on 2016-2024 with the selected epoch / round count; predict every lot (2025-26 is out of sample).
Optional --exclude <parquet with column winner>: drop lots won by those firms from the fitting data (robustness).

Usage: train_fair.py <lots_e8.parquet> <outdir> [--exclude file] [--tag name]
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("lots")
ap.add_argument("out")
ap.add_argument("--exclude", default=None)
ap.add_argument("--tag", default="all")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--max_epochs", type=int, default=12)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


df = pd.read_parquet(args.lots)
df["date"] = pd.to_datetime(df.event_date)
df["year"] = df.date.dt.year.clip(upper=2024)            # 2025-26 mapped to the last fitted year level
df["month"] = df.date.dt.month
df["log_value"] = np.log(df.lot_value)
df["log_lots"] = np.log(df.n_lots_in_tender.clip(1, 500).astype(float))
df["log_priced"] = np.log(df.n_priced.clip(1, 30).astype(float))
df["log_bidders"] = np.log(df.n_bidders.clip(1, 30).astype(float))
df["nbid_cat"] = df.n_priced.clip(1, 8).astype(int).astype(str)
period = np.where(df.date < "2024-01-01", "fit_dev", np.where(df.date < "2025-01-01", "hold2024", "oos"))
df["period"] = period
fitmask = np.ones(len(df), bool)
if args.exclude:
    ex = set(pd.read_parquet(args.exclude).winner)
    fitmask = ~df.winner.isin(ex).values
    log("excluding lots won by", len(ex), "firms from fitting:", int((~fitmask & (period != "oos")).sum()), "lots")

# size band = 20 quantile bins of the estimate (pre-2024 cut points)
qs = np.quantile(df.log_value[period == "fit_dev"], np.linspace(0, 1, 21)[1:-1])
df["size_band"] = np.digitize(df.log_value, qs).astype(str)

CAT_BASE = ["cpv2", "cpv3", "cpv4", "cpv5", "buyer_region", "method", "buyer_kind", "category", "size_band",
            "year", "month"]
NUM_BASE = ["log_value", "log_lots"]
SETS = {"nocomp": (CAT_BASE, NUM_BASE), "comp": (CAT_BASE + ["nbid_cat"], NUM_BASE + ["log_priced", "log_bidders"])}

# vocabularies from pre-2025 data; rare (<30) levels -> 0
codes = {}
pre = period != "oos"
for col in set(CAT_BASE + ["nbid_cat"]):
    s = df[col].astype(str).fillna("na")
    vc = s[pre].value_counts()
    keep = vc.index[vc >= 30]
    m = {k: i + 1 for i, k in enumerate(keep)}
    codes[col] = s.map(m).fillna(0).astype(np.int64).values
    log(col, "levels", len(m))
num_all = {c: df[c].values.astype(np.float32) for c in set(NUM_BASE + ["log_priced", "log_bidders"])}
y = df.y.values.astype(np.float32)


class MLP(nn.Module):
    def __init__(self, cards, n_num, hidden=(512, 256, 128), p=0.1):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(k + 1, min(32, (k + 1) // 2 + 2)) for k in cards])
        d = sum(e.embedding_dim for e in self.embs) + n_num
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
            d = h
        self.body = nn.Sequential(*layers, nn.Linear(d, 1))
        self.emb_drop = nn.Dropout(0.05)

    def forward(self, xc, xn):
        e = torch.cat([emb(xc[:, i]) for i, emb in enumerate(self.embs)] + [xn], 1)
        return self.body(self.emb_drop(e)).squeeze(1)


def mats(cats, nums):
    Xc = np.stack([codes[c] for c in cats], 1)
    Xn = np.stack([num_all[c] for c in nums], 1)
    return Xc, Xn


def train_mlp(Xc, Xn, idx_tr, idx_va, epochs, seed, mu, sd):
    torch.manual_seed(seed); np.random.seed(seed)
    cards = Xc.max(0)
    model = MLP(cards, Xn.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gXc = torch.tensor(Xc, device=dev); gXn = torch.tensor((Xn - mu) / sd, device=dev); gy = torch.tensor(y, device=dev)
    tr = torch.tensor(idx_tr, device=dev)
    hist = []
    bs = 4096
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = nn.functional.mse_loss(model(gXc[b], gXn[b]), gy[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sched.step()
        rec = {"epoch": ep + 1, "train_mse": tot / len(perm)}
        if idx_va is not None:
            p = predict(model, gXc, gXn, idx_va)
            rec["val_mse"] = float(np.mean((p - y[idx_va]) ** 2))
        hist.append(rec)
        log(f"  seed {seed} ep {ep + 1}", rec)
    return model, hist, gXc, gXn


@torch.no_grad()
def predict(model, gXc, gXn, idx):
    model.eval()
    out = []
    for i in range(0, len(idx), 65536):
        b = torch.tensor(idx[i:i + 65536], device=dev)
        out.append(model(gXc[b], gXn[b]).float().cpu().numpy())
    return np.concatenate(out)


def r2(p, t):
    return float(1 - np.mean((p - t) ** 2) / np.var(t))


i_dev = np.flatnonzero((period == "fit_dev") & fitmask)
i_hold = np.flatnonzero(period == "hold2024")               # holdout evaluated on all 2024 lots
i_full = np.flatnonzero((period != "oos") & fitmask)
i_all = np.arange(len(df))
preds = pd.DataFrame({"row": i_all})
report = {"tag": args.tag, "n_dev": int(len(i_dev)), "n_hold2024": int(len(i_hold)), "n_full": int(len(i_full)),
          "n_oos": int((period == "oos").sum()), "device": dev, "models": {}}
log("rows", report)
base_mse = float(np.var(y[i_hold]))

for fs, (cats, nums) in SETS.items():
    Xc, Xn = mats(cats, nums)
    # ---------- MLP ----------
    mu, sd = Xn[i_dev].mean(0), Xn[i_dev].std(0) + 1e-6
    hists, best_eps, hold_preds = [], [], []
    for s in range(args.seeds):
        m, h, gXc, gXn = train_mlp(Xc, Xn, i_dev, i_hold, args.max_epochs, 100 + s, mu, sd)
        hists.append(h)
    mean_val = np.mean([[r["val_mse"] for r in h] for h in hists], 0)
    best_ep = int(np.argmin(mean_val) + 1)
    log(fs, "MLP best epoch on 2024 holdout", best_ep, "val mse", mean_val[best_ep - 1])
    # dev-model holdout predictions at the best epoch: retrain dev models with best_ep (cosine schedule length matters)
    mu, sd = Xn[i_full].mean(0), Xn[i_full].std(0) + 1e-6
    hp, fp = [], []
    for s in range(args.seeds):
        m, _, gXc, gXn = train_mlp(Xc, Xn, i_dev, None, best_ep, 200 + s, Xn[i_dev].mean(0), Xn[i_dev].std(0) + 1e-6)
        hp.append(predict(m, gXc, gXn, i_hold))
        m, _, gXc, gXn = train_mlp(Xc, Xn, i_full, None, best_ep, 300 + s, mu, sd)
        fp.append(predict(m, gXc, gXn, i_all))
    hp = np.mean(hp, 0); fp = np.mean(fp, 0)
    preds[f"mlp_{fs}_hold"] = np.nan
    preds.loc[i_hold, f"mlp_{fs}_hold"] = hp
    preds[f"mlp_{fs}"] = fp
    report["models"][f"mlp_{fs}"] = {"best_epoch": best_ep, "hold2024_mse": float(np.mean((hp - y[i_hold]) ** 2)),
                                     "hold2024_r2": r2(hp, y[i_hold]),
                                     "hold2024_mae": float(np.mean(np.abs(hp - y[i_hold]))),
                                     "curve_val_mse": mean_val.tolist(),
                                     "curve_train_mse": np.mean([[r["train_mse"] for r in h] for h in hists], 0).tolist()}
    log(fs, "MLP", report["models"][f"mlp_{fs}"]["hold2024_r2"])
    # ---------- LightGBM ----------
    X = pd.DataFrame({c: codes[c] for c in cats} | {c: num_all[c] for c in nums})
    params = dict(objective="regression", learning_rate=0.05, num_leaves=255, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=8,
                  cat_smooth=20, verbose=-1, num_threads=8, max_bin=255)
    dtr = lgb.Dataset(X.iloc[i_dev], y[i_dev], categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(X.iloc[i_hold], y[i_hold], reference=dtr)
    ev = {}
    g = lgb.train(params, dtr, 3000, valid_sets=[dva], valid_names=["hold"],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.record_evaluation(ev), lgb.log_evaluation(200)])
    nr = g.best_iteration
    hp = g.predict(X.iloc[i_hold], num_iteration=nr)
    g2 = lgb.train(params, lgb.Dataset(X.iloc[i_full], y[i_full], categorical_feature=cats), int(nr * 1.1))
    preds[f"lgb_{fs}_hold"] = np.nan
    preds.loc[i_hold, f"lgb_{fs}_hold"] = hp
    preds[f"lgb_{fs}"] = g2.predict(X)
    imp = dict(zip(cats + nums, g2.feature_importance("gain").tolist()))
    report["models"][f"lgb_{fs}"] = {"best_iter": int(nr), "hold2024_mse": float(np.mean((hp - y[i_hold]) ** 2)),
                                     "hold2024_r2": r2(hp, y[i_hold]),
                                     "hold2024_mae": float(np.mean(np.abs(hp - y[i_hold]))), "gain": imp}
    log(fs, "LGB", report["models"][f"lgb_{fs}"]["hold2024_r2"])

report["hold2024_var"] = base_mse
report["runtime_s"] = time.time() - T0
preds.to_parquet(f"{args.out}/preds_{args.tag}.parquet")
json.dump(report, open(f"{args.out}/train_report_{args.tag}.json", "w"), indent=1)
log("done")
