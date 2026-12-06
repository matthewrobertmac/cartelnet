"""E2 heterogeneous GNN over tender / buyer-quarter / supplier-quarter nodes (PyG HeteroConv), full-graph training.

Relations (all point forward in time or within the tender's own quarter):
  sq  -bids->     tender   (supplier snapshot in the tender's quarter; edge attrs = the bid: price, rank, won, disqualified)
  bq  -runs->     tender   (buyer snapshot in the tender's quarter)
  tender -hist_s-> sq      (supplier's tenders in the 4 previous quarters, with bid attrs)
  tender -hist_b-> bq      (buyer's tenders in the 4 previous quarters)
  sq  -won_from-> bq, bq -won_by-> sq   (supplier won from buyer in the 4 previous quarters; attr log1p(count))
Usage: python gnn.py <feat_dir> <out_dir> [n_search]"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score as AP
from torch_geometric.nn import GATv2Conv, HeteroConv, MessagePassing

from prep import GROUPS, TENDER_OWN, load, numeric_matrix, onehot

FEAT, OUT = sys.argv[1], sys.argv[2]
NSEARCH = int(sys.argv[3]) if len(sys.argv) > 3 else 4
SEEDS = [1, 2]
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
t0 = time.time()


def log(m):
    print(f"[{(time.time() - t0) / 60:6.1f}m] {m}", flush=True)


# ------------------------------------------------------------------ data
X = load(FEAT)
assert (X.tid.values == np.arange(len(X))).all()
pop = (X.split != "").values
tr_rows = (X.split == "train").values
N, ncols = numeric_matrix(X, tr_rows)
Dm, dcols = onehot(X, tr_rows)
XT_full = np.hstack([N.values, Dm.values]).astype("float32")
own_idx = [ncols.index(c) for c in TENDER_OWN + ["miss_win_rte", "miss_sd_rte"]] + list(range(len(ncols), len(ncols) + len(dcols)))
feat_names = ncols + dcols
y_all = X.y.values.astype("float32")
idx = {k: np.flatnonzero((X.split == k).values) for k in ["train", "val", "test"]}
log(f"tenders {len(X):,}  train {len(idx['train']):,} val {len(idx['val']):,} test {len(idx['test']):,}  feats {XT_full.shape[1]}")


def ent(path):
    E = pd.read_parquet(path).sort_values("id").drop(columns=["id"]).astype("float64")
    for c in E.columns:
        if E[c].max() > 5:
            E[c] = np.log1p(E[c].clip(lower=0))
    E = (E - E.mean()) / E.std().replace(0, 1)
    return torch.tensor(E.fillna(0).values, dtype=torch.float32)


xbq, xsq = ent(f"{FEAT}/bq_nodes.parquet"), ent(f"{FEAT}/sq_nodes.parquet")


def bid_attr(E):
    nb = E.nb.fillna(1).values
    a = np.stack([np.clip(E.rtm.fillna(1).values - 1, 0, 2),
                  (E["rank"].fillna(1).values - 1) / np.maximum(nb - 1, 1), E["rank"].isna().values,
                  E.won.values, E.dq.values, np.clip(E.rte.fillna(1).values, 0, 2), np.log1p(E.n_lots.values)], 1)
    return torch.tensor(a.astype("float32"))


eb = pd.read_parquet(f"{FEAT}/e_bid.parquet")
hs = pd.read_parquet(f"{FEAT}/e_hist_s.parquet")
hb = pd.read_parquet(f"{FEAT}/e_hist_b.parquet")
wf = pd.read_parquet(f"{FEAT}/e_won_from.parquet")
T = lambda a, b: torch.tensor(np.stack([a, b]).astype("int64"))
EI = {("sq", "bids", "tender"): T(eb.sqid.values, eb.tid.values),
      ("bq", "runs", "tender"): T(X.bqid.values, X.tid.values),
      ("tender", "hist_s", "sq"): T(hs.tid.values, hs.sqid.values),
      ("tender", "hist_b", "bq"): T(hb.tid.values, hb.bqid.values),
      ("sq", "won_from", "bq"): T(wf.sqid.values, wf.bqid.values),
      ("bq", "won_by", "sq"): T(wf.bqid.values, wf.sqid.values)}
wfa = torch.tensor(np.log1p(wf.w.values.astype("float32"))[:, None])
EA = {("sq", "bids", "tender"): bid_attr(eb), ("tender", "hist_s", "sq"): bid_attr(hs),
      ("sq", "won_from", "bq"): wfa, ("bq", "won_by", "sq"): wfa}
del eb, hs, hb, wf
EI = {k: v.to(dev) for k, v in EI.items()}
EA = {k: v.to(dev) for k, v in EA.items()}
xbq, xsq = xbq.to(dev), xsq.to(dev)
XT_full_t = torch.tensor(XT_full).to(dev)
y_t = torch.tensor(y_all).to(dev)
idx_t = {k: torch.tensor(v).to(dev) for k, v in idx.items()}
log(f"graph on GPU: edges {sum(v.shape[1] for v in EI.values()):,}  mem {torch.cuda.memory_allocated() / 1e9:.1f} GB")


# ------------------------------------------------------------------ model
class EdgeSAGE(MessagePassing):
    """Mean aggregation of (W_s x_j + W_e e_ij) plus a root term W_d x_i (GraphSAGE with edge features)."""

    def __init__(self, h, edge_dim=0):
        super().__init__(aggr="mean")
        self.ls, self.ld = nn.Linear(h, h), nn.Linear(h, h, bias=False)
        self.le = nn.Linear(edge_dim, h, bias=False) if edge_dim else None

    def forward(self, x, edge_index, edge_attr=None):
        xs, xd = x
        out = self.propagate(edge_index, x=(self.ls(xs), xd), e=edge_attr, size=(xs.size(0), xd.size(0)))
        return out + self.ld(xd)

    def message(self, x_j, e):
        return x_j if self.le is None else x_j + self.le(e)


EDIM = {k: v.shape[1] for k, v in EA.items()}


class HeteroGNN(nn.Module):
    def __init__(self, d_t, h, layers, conv, dropout):
        super().__init__()
        self.inp = nn.ModuleDict({"tender": nn.Linear(d_t, h), "bq": nn.Linear(xbq.shape[1], h), "sq": nn.Linear(xsq.shape[1], h)})
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            rel = {}
            for et in EI:
                if conv == "gat" and et[2] == "tender":
                    rel[et] = GATv2Conv((h, h), h, heads=1, edge_dim=EDIM.get(et), add_self_loops=False)
                else:
                    rel[et] = EdgeSAGE(h, EDIM.get(et, 0))
            self.convs.append(HeteroConv(rel, aggr="sum"))
            self.norms.append(nn.ModuleDict({k: nn.LayerNorm(h) for k in ["tender", "bq", "sq"]}))
        self.drop = dropout
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, 1))

    def forward(self, xt, rows, drop_rel=()):
        x = {"tender": self.inp["tender"](xt), "bq": self.inp["bq"](xbq), "sq": self.inp["sq"](xsq)}
        x = {k: F.relu(v) for k, v in x.items()}
        h0 = x["tender"][rows]
        ei = {k: v for k, v in EI.items() if k[1] not in drop_rel}
        ea = {k: v for k, v in EA.items() if k in ei}
        for conv, norm in zip(self.convs, self.norms):
            m = conv(x, ei, edge_attr_dict=ea)
            x = {k: norm[k](x[k] + F.dropout(F.relu(m[k]), self.drop, self.training)) if k in m else x[k] for k in x}
        return self.head(torch.cat([h0, x["tender"][rows]], 1)).squeeze(1)


def evaluate(model, xt, split, drop_rel=()):
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        s = torch.sigmoid(model(xt, idx_t[split], drop_rel).float()).cpu().numpy()
    return s


def fit(cfg, seed, variant="full", max_steps=700, eval_every=20, patience=5):
    torch.manual_seed(seed); np.random.seed(seed)
    xt = XT_full_t if variant == "full" else XT_full_t[:, own_idx].contiguous()
    model = HeteroGNN(xt.shape[1], cfg["hidden"], cfg["layers"], cfg["conv"], cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20))
    pw = torch.tensor(cfg["pos_weight"], device=dev)
    ytr = y_t[idx_t["train"]]
    yva = y_all[idx["val"]]
    best, best_state, bad, hist = -1, None, 0, []
    for step in range(max_steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(xt, idx_t["train"]).float()
        loss = F.binary_cross_entropy_with_logits(logit, ytr, pos_weight=pw)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % eval_every == 0:
            a = AP(yva, evaluate(model, xt, "val"))
            hist.append({"step": step + 1, "loss": float(loss), "val_ap": a})
            if a > best:
                best, bad = a, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    return model, best, hist, xt


# ------------------------------------------------------------------ random search on validation
rng = np.random.default_rng(42)
search = []
space = dict(hidden=[64, 96], layers=[2, 3], conv=["sage", "gat"], dropout=[0.1, 0.3], lr=[3e-3, 1e-2],
             wd=[1e-4, 1e-3], pos_weight=[1.0, 3.0])
for i in range(NSEARCH):
    cfg = {k: (v[int(rng.integers(len(v)))]) for k, v in space.items()}
    cfg = {k: (float(v) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (int, np.integer)) else str(v))) for k, v in cfg.items()}
    ts = time.time()
    try:
        _, a, hist, _ = fit(cfg, seed=0)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache(); a, hist = float("nan"), []
    search.append({"cfg": cfg, "val_ap": a, "steps": hist[-1]["step"] if hist else 0, "minutes": (time.time() - ts) / 60, "curve": hist})
    log(f"search {i} {cfg} val AP {a:.4f} ({search[-1]['minutes']:.1f} min, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)")
    torch.cuda.empty_cache()
    json.dump(search, open(f"{OUT}/gnn_search.json", "w"), indent=1)
best_cfg = max([s for s in search if s["val_ap"] == s["val_ap"]], key=lambda s: s["val_ap"])["cfg"]
log(f"best {best_cfg}")

# ------------------------------------------------------------------ final: 3 seeds (ensemble mean), plus ablation without tabular history on tenders
scores = {"tid": np.r_[idx["val"], idx["test"]]}
finals = []
models = []
for seed in SEEDS:
    m, a, hist, xt = fit(best_cfg, seed)
    sv, st = evaluate(m, xt, "val"), evaluate(m, xt, "test")
    scores[f"gnn_s{seed}"] = np.r_[sv, st]
    finals.append({"seed": seed, "val_ap": a, "test_ap": AP(y_all[idx["test"]], st), "curve": hist})
    log(f"final seed {seed} val {a:.4f} test {finals[-1]['test_ap']:.4f}")
    models.append(m)
m_own, a_own, hist_own, xt_own = fit(best_cfg, 1, variant="own")
scores["gnn_own"] = np.r_[evaluate(m_own, xt_own, "val"), evaluate(m_own, xt_own, "test")]
log(f"ablation tender-own features only: val {a_own:.4f}")
S = pd.DataFrame(scores)
S["gnn"] = S[[f"gnn_s{s}" for s in SEEDS]].mean(1)
S.to_parquet(f"{OUT}/scores_gnn.parquet")

# ------------------------------------------------------------------ attributions on validation (seed-1 model)
m = models[0]
yva = y_all[idx["val"]]
base = AP(yva, evaluate(m, XT_full_t, "val"))
attr = {"base_val_ap": base, "relation_drop": {}, "feature_group_perm": {}}
for rel in ["bids", "runs", "hist_s", "hist_b", "won_from", "won_by"]:
    attr["relation_drop"][rel] = base - AP(yva, evaluate(m, XT_full_t, "val", drop_rel=(rel,)))
attr["relation_drop"]["all_history(hist_s,hist_b,won_from,won_by)"] = base - AP(
    yva, evaluate(m, XT_full_t, "val", drop_rel=("hist_s", "hist_b", "won_from", "won_by")))
g = torch.Generator(device=dev).manual_seed(0)
groups = dict(GROUPS)
groups["categoricals(method,cpv,region)"] = dcols
for name, cols in groups.items():
    ci = [feat_names.index(c) for c in cols if c in feat_names]
    if name == "tender":
        ci += [feat_names.index("miss_win_rte"), feat_names.index("miss_sd_rte")]
    xp = XT_full_t.clone()
    perm = torch.randperm(xp.shape[0], device=dev, generator=g)
    xp[:, ci] = xp[perm][:, ci]
    attr["feature_group_perm"][name] = base - AP(yva, evaluate(m, xp, "val"))
    del xp
log(f"attributions {attr}")
json.dump({"search": search, "best_cfg": best_cfg, "final": finals, "ablation_own": {"val_ap": a_own, "curve": hist_own},
           "attributions_val": attr, "minutes": (time.time() - t0) / 60,
           "graph": {k[1]: int(v.shape[1]) for k, v in EI.items()},
           "nodes": {"tender": int(len(X)), "bq": int(xbq.shape[0]), "sq": int(xsq.shape[0])}},
          open(f"{OUT}/gnn.json", "w"), indent=1, default=float)
log("done")
