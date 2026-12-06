"""
Stage `explain`: what the models use, and where they fail (test origin, final models).

  * LightGBM: TreeSHAP (mean |SHAP| per feature, beeswarm sample)
  * CartelNet: permutation importance by feature family (tabular columns permuted across firms),
    branch knock-outs (graph edges removed; identity tokens zeroed), integrated gradients on the
    tabular input, attention-pooling weights over the bid sequence, and a t-SNE map of the
    penultimate representation
  * training curves of the final configuration (from the dev seeds)
No firm identifiers are written: examples are indexed by rank only.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

from .build import TOKEN_NUM
from .common import FINAL, MOD, TAB, TEST, log, update_metrics
from .data import ALL, FAMILIES, Preprocessor, load_origin, panel, population
from .dl import DEV, Prepared, build_model, predict
from .metrics import ap


def lightgbm_shap(te: pd.DataFrame) -> None:
    import lightgbm as lgb
    import shap                 # both imported lazily: LightGBM's libomp + torch's libomp deadlock in sparse ops on macOS
    m = lgb.Booster(model_file=str(MOD / "B5_lightgbm_final.txt"))
    rng = np.random.default_rng(0)
    idx = np.r_[np.flatnonzero(te.y == 1), rng.choice(np.flatnonzero(te.y == 0), 6000, replace=False)]
    X = te.iloc[idx][ALL]
    sv = shap.TreeExplainer(m).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.DataFrame({"feature": ALL, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(TAB / "shap_lightgbm.csv", index=False)
    top = imp.feature.head(15).tolist()
    # beeswarm data: SHAP value + feature percentile for the top features
    rows = []
    for f in top:
        j = ALL.index(f)
        pct = X[f].rank(pct=True).fillna(0.5).to_numpy()
        sub = rng.choice(len(X), 1500, replace=False)
        rows.append(pd.DataFrame({"feature": f, "shap": sv[sub, j], "pct": pct[sub]}))
    pd.concat(rows).to_csv(TAB / "shap_lightgbm_beeswarm.csv", index=False)


def load_final(name: str):
    ck = torch.load(MOD / f"{name}_final.pt", map_location="cpu", weights_only=False)
    pre = Preprocessor().fit(panel(FINAL), ck["cols"])
    p = Prepared(load_origin(TEST, pre), ck["arch"], ck["use_ident"], DEV)
    model = build_model(ck["arch"], ck["cfg"], p.x.shape[1] if p.x is not None else 1, ck["use_ident"]).to(DEV)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, p, pre, ck


def permutation_importance(model, p: Prepared, pre: Preprocessor, reps: int = 3) -> pd.DataFrame:
    y = p.o.y[p.pop_idx]
    base = ap(y, predict(model, p, DEV))
    rows = [{"family": "(none)", "ap": base, "drop": 0.0}]
    rng = np.random.default_rng(0)
    x0 = p.x.clone() if p.x is not None else None
    names = pre.names
    for fam, cols in (FAMILIES.items() if p.x is not None else []):
        j = [i for i, n in enumerate(names) if n in cols or n.replace("missing:", "") in cols]
        drops = []
        for r in range(reps):
            perm = torch.from_numpy(rng.permutation(len(x0))).to(DEV)
            p.x = x0.clone()
            p.x[:, j] = x0[perm][:, j]
            drops.append(base - ap(y, predict(model, p, DEV)))
        p.x = x0
        rows.append({"family": fam, "ap": base - np.mean(drops), "drop": float(np.mean(drops)), "sd": float(np.std(drops))})
    # branch knock-outs
    if p.g is not None:
        g0 = p.g
        names = {"cob_shared": "Graph: co-bid relation", "cob_partner_wins": "Graph: partner-wins relation",
                 "idn_contact": "Graph: shared-contact relation", "idn_file": "Graph: reused-file relation",
                 "idn_file_tender": "Graph: same-tender-file relation"}
        for rel in [r for r in g0 if r in names]:
            p.g = dict(g0)
            n = g0[rel].shape[0]
            p.g[rel] = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long), torch.empty(0), (n, n)).to(DEV)
            v = ap(y, predict(model, p, DEV))
            rows.append({"family": names[rel] + " removed", "ap": v, "drop": base - v})
        p.g = g0
    if p.has_seq:
        s0 = p.seq_x
        for label, cols in (("Sequence: identity tokens zeroed", [16, 17]),
                            ("Sequence: price tokens zeroed", [2, 3, 4, 8, 9, 10, 11, 21, 22, 23]),
                            ("Sequence: outcome tokens zeroed", [5, 6, 14, 15])):
            p.seq_x = s0.copy()
            p.seq_x[..., cols] = 0
            v = ap(y, predict(model, p, DEV))
            rows.append({"family": label, "ap": v, "drop": base - v})
        p.seq_x = s0
    return pd.DataFrame(rows)


def integrated_gradients(model, p: Prepared, pre: Preprocessor, n_targets: int = 3000, steps: int = 16) -> pd.DataFrame:
    """IG on the tabular input of every node (baseline = training mean, i.e. 0 after standardisation)
    for the summed logit of the top-ranked test firms; graph models propagate through neighbours."""
    s = predict(model, p, DEV)
    top = p.pop_idx[np.argsort(-s)[:n_targets]]
    tgt = torch.from_numpy(top).to(DEV)
    x0 = p.x
    total = torch.zeros_like(x0)
    model.eval()
    for a in np.linspace(1 / steps, 1, steps):
        xa = (x0 * float(a)).detach().requires_grad_(True)
        node_h = model.node_states(xa, p.g)
        seq = p.seq_batch(top, DEV) if p.has_seq else None
        out = model(tgt, node_h, xa, seq).sum()
        grad, = torch.autograd.grad(out, xa)
        total += grad.detach()
    attr = (x0 * total / steps).abs().sum(0).cpu().numpy() / n_targets
    return pd.DataFrame({"feature": pre.names, "ig": attr}).sort_values("ig", ascending=False)


def attention(model, p: Prepared, n: int = 4000) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = predict(model, p, DEV)
    order = np.argsort(-s)
    top = p.pop_idx[order[:n]]
    _, attn = predict(model, p, DEV, idx=top, return_attn=True)
    rows, ex = [], []
    off = 0
    for a in attn:
        for i in range(a.shape[0]):
            fi = top[off + i]
            L = int(p.o.lengths[fi])
            w = a[i, :L]
            toks = p.o.seq_x[fi, :L].astype(np.float32)
            for col in ("rival_shares_identifier", "same_tender_file", "won", "close_loser", "single_bidder", "disqualified"):
                j = TOKEN_NUM.index(col)
                m = toks[:, j] > 0.5
                if m.any() and (~m).any():
                    rows.append({"token_type": col, "attn_ratio": float(w[m].mean() / max(w[~m].mean(), 1e-9)),
                                 "y": float(p.o.y[fi])})
            if p.o.y[fi] == 1 and len(ex) < 3 and L >= 8:
                ex.append(pd.DataFrame({"example": len(ex), "rank": off + i + 1, "position": np.arange(L), "attention": w,
                                        **{c: toks[:, TOKEN_NUM.index(c)] for c in
                                           ("years_before_origin", "rival_shares_identifier", "same_tender_file", "won",
                                            "close_loser", "log_rel_to_min")}}))
        off += a.shape[0]
    return pd.DataFrame(rows), (pd.concat(ex) if ex else pd.DataFrame())


@torch.no_grad()
def embeddings(model, p: Prepared, n_neg: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    pop = p.pop_idx
    y = p.o.y[pop]
    sel = np.r_[pop[y == 1], rng.choice(pop[y == 0], n_neg, replace=False)]
    feats = {}

    def hook(_, inp, __):
        feats["h"] = inp[0].detach().float().cpu().numpy()
    h = model.head[-1].register_forward_hook(hook)
    node_h = model.node_states(p.x, p.g)
    hs, logits = [], []
    for s in range(0, len(sel), 2048):
        b = sel[s:s + 2048]
        seq = p.seq_batch(b, DEV) if p.has_seq else None
        logits.append(model(torch.from_numpy(b).to(DEV), node_h, p.x, seq).float().cpu().numpy())
        hs.append(feats["h"])
    h.remove()
    H = np.concatenate(hs)
    Z = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(H)
    return pd.DataFrame({"x": Z[:, 0], "y_": Z[:, 1], "label": p.o.y[sel], "logit": np.concatenate(logits),
                         "identity_link": (p.o.frame.n_identity_links.to_numpy()[sel] > 0).astype(int),
                         "log_bids": np.log10(p.o.frame.n_bids.to_numpy()[sel])})


def run(args: list | None = None) -> None:
    """`explain` = everything; `explain dl` = deep-model attributions only (no LightGBM in this process)."""
    te = population(TEST)
    if not args or "dl" not in args:
        log("LightGBM SHAP")
        lightgbm_shap(te)
    out = {}
    todo = [a for a in (args or []) if a.startswith("D")] or ["D4_cartelnet", "D3_firm_gnn", "D1_mlp", "D2_bidseq_transformer"]
    for name in todo:
        if not (MOD / f"{name}_final.pt").exists():
            continue
        log(f"explaining {name}")
        model, p, pre, ck = load_final(name)
        f = TAB / f"perm_importance_{name}.csv"
        if not f.exists():
            pi = permutation_importance(model, p, pre)
            pi["model"] = name
            pi.to_csv(f, index=False)
        out[name] = pd.read_csv(f).to_dict("records")
        if name == "D4_cartelnet":
            if not (TAB / "ig_cartelnet.csv").exists():
                integrated_gradients(model, p, pre).to_csv(TAB / "ig_cartelnet.csv", index=False)
            a, ex = attention(model, p)
            a.to_csv(TAB / "attention_by_token.csv", index=False)
            ex.to_csv(TAB / "attention_examples.csv", index=False)
            if not (TAB / "tsne_cartelnet.csv").exists():
                embeddings(model, p).to_csv(TAB / "tsne_cartelnet.csv", index=False)
        if name == "D2_bidseq_transformer":
            a, _ = attention(model, p)
            a.to_csv(TAB / "attention_by_token_seq.csv", index=False)
        del model, p
    update_metrics("explain", out)
