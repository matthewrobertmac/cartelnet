"""E3 step 3 (CPU): firm-level head on TGN snapshots, with the capstone split, metrics and cluster bootstrap.

Variants (all with the same MLP head and the same small grid, selected on validation 2022):
  tgn      memory + temporal-attention embedding + recency/volume of the stream (no static features)
  tgn_tab  tgn features concatenated with the capstone's 68 static firm features (Preprocessor)
  tab      the static features alone through the same head (internal control for the head itself)
Dev fit: train origins 2018/19/20, early stopping on val 2022.  Test: refit on 2018-2022 (the capstone's
final_fit origins) for the selected epoch count, 5 seeds averaged, scored once on the 2024 origin.

usage: head.py select <snap.npz> ...      -> val AP per snapshot (TGN epoch selection, tgn variant only)
       head.py final  <snap.npz>          -> grid on val, refit, test once, bootstrap, scores + results
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import os
ROOT = Path(os.environ.get("CAPSTONE_ROOT", "/Users/taras/DeepLearning/cartel-capstone"))
sys.path.insert(0, str(ROOT / "src"))
from capstone.data import ALL, Preprocessor, population  # noqa: E402
from capstone.labels import clusters  # noqa: E402
from capstone.metrics import ap, boot_metric, ci, draws, p_at, summary  # noqa: E402

HERE = Path(__file__).resolve().parent
TRAIN, VAL, FINAL, TEST = ["2018-12-31", "2019-12-31", "2020-12-31"], "2022-12-31", \
    ["2018-12-31", "2019-12-31", "2020-12-31", "2021-12-31", "2022-12-31"], "2024-12-31"
NODES = pd.read_parquet(HERE / "data" / "nodes.parquet").set_index("edrpou").nid
torch.set_num_threads(8)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tgn_feats(snap, T, nid):
    m = snap[f"{T}__mem"][nid].astype(np.float32)
    e = snap[f"{T}__emb"][nid].astype(np.float32)
    dt = snap[f"{T}__dt_last"][nid].astype(np.float32)
    c = snap[f"{T}__cnt"][nid].astype(np.float32)
    return np.hstack([m, e, np.log1p(dt)[:, None], np.log1p(c)[:, None], (c > 0)[:, None].astype(np.float32)])


def block(snap, T):
    p = population(T)
    nid = NODES.reindex(p.edrpou).to_numpy()
    assert not np.isnan(nid.astype(float)).any()
    return p, tgn_feats(snap, T, nid.astype(np.int64)) if snap is not None else None


class Head(nn.Module):
    def __init__(self, d, h=256, p=0.3):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h // 2), nn.ReLU(),
                               nn.Dropout(p), nn.Linear(h // 2, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


def fit(Xtr, ytr, Xva=None, yva=None, lr=1e-3, drop=0.3, wd=1e-4, epochs=40, patience=6, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Head(Xtr.shape[1], p=drop).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.from_numpy(Xtr).to(DEV), torch.from_numpy(ytr.astype(np.float32)).to(DEV)
    best, best_ep, best_state, hist, bad = -1, 0, None, [], 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(Xt))
        tl = 0.0
        for k in range(0, len(perm), 512):
            i = torch.from_numpy(perm[k:k + 512]).to(DEV)
            loss = nn.functional.binary_cross_entropy_with_logits(net(Xt[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(i)
        rec = {"epoch": ep, "train_loss": tl / len(perm)}
        if Xva is not None:
            s = predict(net, Xva)
            rec["val_ap"] = ap(yva, s)
            if rec["val_ap"] > best:
                best, best_ep, bad = rec["val_ap"], ep, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
        hist.append(rec)
        if Xva is not None and bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best, best_ep, hist


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(X).to(DEV))).cpu().numpy()


class Std:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self

    def transform(self, X):
        return np.clip((X - self.mu) / self.sd, -6, 6).astype(np.float32)


def design(variant, origins, snap, fit_on=None):
    """Feature matrix for `variant` over `origins`; scalers fitted on `fit_on` origins (default: same)."""
    blocks = [block(snap if variant != "tab" else None, T) for T in origins]
    frame = pd.concat([b[0] for b in blocks], ignore_index=True)
    return frame, blocks


def build(variant, snap, fit_origins, apply_sets):
    fr_fit, bl_fit = design(variant, fit_origins, snap)
    parts_fit = []
    if variant in ("tgn", "tgn_tab"):
        st = Std().fit(np.vstack([b[1] for b in bl_fit]))
        parts_fit.append(st.transform(np.vstack([b[1] for b in bl_fit])))
    if variant in ("tab", "tgn_tab"):
        pre = Preprocessor().fit(fr_fit, ALL)
        parts_fit.append(pre.transform(fr_fit))
    out = [(fr_fit, np.hstack(parts_fit).astype(np.float32))]
    for origins in apply_sets:
        fr, bl = design(variant, origins, snap)
        parts = []
        if variant in ("tgn", "tgn_tab"):
            parts.append(st.transform(np.vstack([b[1] for b in bl])))
        if variant in ("tab", "tgn_tab"):
            parts.append(pre.transform(fr))
        out.append((fr, np.hstack(parts).astype(np.float32)))
    return out


GRID = [dict(lr=1e-3, drop=0.3), dict(lr=3e-4, drop=0.3), dict(lr=1e-3, drop=0.5), dict(lr=3e-4, drop=0.5)]


def select(paths):
    rows = []
    for p in paths:
        snap = np.load(p)
        (ftr, Xtr), (fva, Xva) = build("tgn", snap, TRAIN, [[VAL]])
        aps = [fit(Xtr, ftr.y.to_numpy(), Xva, fva.y.to_numpy(), seed=s)[1] for s in range(3)]
        rows.append({"snapshot": str(p), "val_ap_mean": float(np.mean(aps)), "val_ap_seeds": aps,
                     "val_base_rate": float(fva.y.mean())})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def final(path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = np.load(path)
    res, scores_val, scores_test, curves = {}, {}, {}, {}
    for variant in ("tgn", "tgn_tab", "tab"):
        (ftr, Xtr), (fva, Xva) = build(variant, snap, TRAIN, [[VAL]])
        ytr, yva = ftr.y.to_numpy(), fva.y.to_numpy()
        grid = []
        for g in GRID:
            fits = [fit(Xtr, ytr, Xva, yva, seed=s, **g) for s in range(3)]
            grid.append({**g, "val_ap": float(np.mean([f[1] for f in fits])),
                         "best_epoch": int(np.median([f[2] for f in fits])), "hist": fits[0][3]})
            print(variant, g, grid[-1]["val_ap"], grid[-1]["best_epoch"], flush=True)
        bestg = max(grid, key=lambda r: r["val_ap"])
        hp = {k: bestg[k] for k in ("lr", "drop")}
        # dev-model validation scores (5 seeds, early-stopped) for the record
        sv = np.mean([predict(fit(Xtr, ytr, Xva, yva, seed=s, **hp)[0], Xva) for s in range(5)], 0)
        scores_val[variant] = sv
        # refit on final_fit origins with the selected epoch count, score test once
        (ffi, Xfi), (fte, Xte) = build(variant, snap, FINAL, [[TEST]])
        st = np.mean([predict(fit(Xfi, ffi.y.to_numpy(), epochs=bestg["best_epoch"], seed=s, **hp)[0], Xte)
                      for s in range(5)], 0)
        scores_test[variant] = st
        curves[variant] = bestg["hist"]
        res[variant] = {"hp": hp, "best_epoch": bestg["best_epoch"],
                        "grid": [{k: v for k, v in r.items() if k != "hist"} for r in grid],
                        "val": summary(yva, sv)}
        test_frame = fte
    # ---------------- test evaluation (once) ----------------
    y = test_frame.y.to_numpy()
    ds = draws(clusters(test_frame), 2000, 20261119)
    S = dict(scores_test)
    ref = {}
    for k, f in (("D4_cartelnet", "test__D4_cartelnet.parquet"), ("D1_mlp", "test__D1_mlp.parquet")):
        fp = ROOT / "outputs" / "scores" / f
        if fp.exists():
            s = pd.read_parquet(fp).set_index("edrpou").score.reindex(test_frame.edrpou).to_numpy(float)
            assert not np.isnan(s).any()
            S[k] = s
    for k, s in S.items():
        b = boot_metric(y, s, ds, ap)
        m = summary(y, s)
        m["pr_auc_ci"] = ci(b)
        m["p@250_ci"] = ci(boot_metric(y, s, ds, lambda yy, ss: p_at(yy, ss, 250)))
        ref.setdefault("test", {})[k] = m
    paired = []
    for a in ("tgn", "tgn_tab", "tab"):
        for b in ("D4_cartelnet", "D1_mlp", "tab"):
            if b not in S or a == b:
                continue
            da = boot_metric(y, S[a], ds, ap) - boot_metric(y, S[b], ds, ap)
            paired.append({"a": a, "b": b, "delta_pr_auc": ap(y, S[a]) - ap(y, S[b]), "ci": ci(da),
                           "p_one_sided": float(np.mean(da <= 0))})
    res["test"] = ref["test"]
    res["paired"] = paired
    # scores keyed by row position only (no identifiers); edrpou kept in a local-only file for the figure join
    pd.DataFrame({"y": y, **{k: v for k, v in S.items()}}).to_parquet(out_dir / "test_scores_noid.parquet")
    pd.DataFrame({"y": fva.y.to_numpy(), **scores_val}).to_parquet(out_dir / "val_scores_noid.parquet")
    json.dump(curves, open(out_dir / "head_curves.json", "w"))
    json.dump(res, open(out_dir / "head_results.json", "w"), indent=1, default=float)
    print(json.dumps({k: res["test"][k]["pr_auc"] for k in res["test"]}), flush=True)
    print(json.dumps(paired, default=float), flush=True)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "select":
        r = select(sys.argv[2:])
        tag = Path(sys.argv[2]).parent.name
        json.dump(r, open(HERE / "logs" / f"select_{tag}.json", "w"), indent=1)
    else:
        final(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else HERE / "results_tmp")
