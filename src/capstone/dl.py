"""
Training engine shared by every deep-learning model.

* mini-batches of target firms, drawn from one origin at a time (an origin is one graph);
* for graph models the relational GNN runs full-graph on that origin at each step (about 60k nodes,
  ~1.8M directed edges), then the batch rows are read out; the Transformer encodes only batch firms;
* AdamW, linear warm-up then cosine decay over `max_epochs`, gradient clipping at 1.0;
* early stopping on validation PR-AUC (average precision) with `patience` epochs; the best state is kept;
* a refit with a fixed epoch budget reproduces the same schedule and stops at that epoch.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import FEAT, log
from .data import SEQ_IDENTITY_TOKENS, Origin
from .models import ARCHS, CartelNet, loss_fn


def device() -> torch.device:
    import os
    if os.getenv("CAPSTONE_DEVICE"):
        return torch.device(os.environ["CAPSTONE_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


DEV = device()


def _norm_adj(dst: np.ndarray, src: np.ndarray, w: np.ndarray, n: int, dev) -> torch.Tensor:
    """Row-normalised sparse adjacency: (A h)[u] = sum_v w_uv h_v / sum_v w_uv (mean aggregation)."""
    keep = w > 0
    dst, src, w = dst[keep], src[keep], w[keep].astype(np.float32)
    deg = np.bincount(dst, weights=w, minlength=n)
    vals = w / np.maximum(deg[dst], 1e-9)
    A = torch.sparse_coo_tensor(torch.from_numpy(np.stack([dst, src])).long(), torch.from_numpy(vals.astype(np.float32)),
                                (n, n)).coalesce()
    return A.to(dev)


def graph_tensors(o: Origin, dev, use_ident: bool = True) -> dict:
    """Typed relations as sparse adjacencies. Edge attributes become relation weights:
    co-bid attrs = [log1p(shared)/4, a_win, b_win, none_won, rel_gap]; identity attrs = 6 kind flags."""
    g, n = o.graph, int(o.graph["n"])
    a, b, ca = g["cob_src"], g["cob_dst"], g["cob_attr"]
    s2, d2 = np.r_[a, b], np.r_[b, a]                         # message src -> dst, both directions
    shared = np.r_[ca[:, 0], ca[:, 0]]
    nbr_wins = np.r_[ca[:, 2], ca[:, 1]]                      # for dst=a (src=b): share won by b
    out = {"cob_shared": _norm_adj(d2, s2, shared + 1e-3, n, dev),
           "cob_partner_wins": _norm_adj(d2, s2, nbr_wins, n, dev)}
    if use_ident:
        ia, ib, k = g["idn_src"], g["idn_dst"], g["idn_attr"]
        s3, d3 = np.r_[ia, ib], np.r_[ib, ia]
        kk = np.r_[k, k]
        out["idn_contact"] = _norm_adj(d3, s3, kk[:, :4].max(1), n, dev)
        out["idn_file"] = _norm_adj(d3, s3, kk[:, 4], n, dev)
        out["idn_file_tender"] = _norm_adj(d3, s3, kk[:, 5], n, dev)
    return out


class Prepared:
    """An origin moved to tensors for one model variant."""

    def __init__(self, o: Origin, arch: str, use_ident: bool, dev):
        self.o, self.T = o, o.T
        br = ARCHS[arch]
        self.x = torch.from_numpy(o.x).to(dev) if "tab" in br else None
        self.g = graph_tensors(o, dev, use_ident) if "graph" in br else None
        self.has_seq = "seq" in br
        self.seq_x = o.seq_x
        if self.has_seq and not use_ident:
            self.seq_x = o.seq_x.copy()
            self.seq_x[..., SEQ_IDENTITY_TOKENS] = 0
        self.pop_idx = np.flatnonzero(o.pop)
        self.y = torch.from_numpy(o.y).to(dev)

    def seq_batch(self, idx: np.ndarray, dev):
        lens = self.o.lengths[idx]
        L = int(max(1, lens.max()))
        x = torch.from_numpy(self.seq_x[idx, :L].astype(np.float32)).to(dev)
        c = torch.from_numpy(self.o.seq_c[idx, :L].astype(np.int64)).to(dev)
        return x, c, torch.from_numpy(np.maximum(lens, 1)).to(dev)


def build_model(arch: str, cfg: dict, d_tab: int, use_ident: bool = True) -> CartelNet:
    vocab = json.loads((FEAT / "vocab.json").read_text())
    from .build import L, TOKEN_NUM
    return CartelNet(arch, d_tab, len(TOKEN_NUM), len(vocab["cpv2"]), len(vocab["region"]), L, cfg, use_ident)


def lr_at(step: int, total: int, warm: int, base: float) -> float:
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


@torch.no_grad()
def predict(model: CartelNet, p: Prepared, dev, chunk: int = 4096, idx: np.ndarray | None = None,
            return_attn: bool = False):
    model.eval()
    idx = p.pop_idx if idx is None else idx
    node_h = model.node_states(p.x, p.g)
    outs, attns = [], []
    # length-sorted chunks (less padding); order restored at the end (kept as given when attention is returned)
    order = np.arange(len(idx)) if (return_attn or not p.has_seq) else np.argsort(p.o.lengths[idx], kind="stable")
    for s in range(0, len(idx), chunk):
        b = idx[order[s:s + chunk]]
        seq = p.seq_batch(b, dev) if p.has_seq else None
        r = model(torch.from_numpy(b).to(dev), node_h, p.x, seq, return_attn=return_attn)
        if return_attn:
            r, a = r
            attns.append(a.float().cpu().numpy())
        outs.append(r.float().cpu().numpy())
    logits = np.empty(len(idx), np.float32)
    logits[order] = np.concatenate(outs)
    return (logits, attns) if return_attn else logits


def make_batches(p: Prepared, bs: int, rng) -> list[np.ndarray]:
    """Random batches; for sequence models, length-bucketed (sort by length + noise, then cut), so a batch
    of short histories is not padded to 128 tokens. Batch order is shuffled by the caller."""
    n_b = math.ceil(len(p.pop_idx) / bs)
    if not p.has_seq:
        return np.array_split(rng.permutation(p.pop_idx), n_b)
    key = p.o.lengths[p.pop_idx] + rng.uniform(0, 4, len(p.pop_idx))
    return np.array_split(p.pop_idx[np.argsort(key)], n_b)


def fit(arch: str, cfg: dict, train: list[Prepared], val: Prepared | None, seed: int, max_epochs: int,
        patience: int = 5, fixed_epochs: int | None = None, use_ident: bool = True, verbose: bool = True,
        time_budget: float | None = None):
    """Returns (model at best/fixed epoch, history list, best_epoch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    d_tab = train[0].x.shape[1] if train[0].x is not None else 1
    model = build_model(arch, cfg, d_tab, use_ident).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n_pos = sum(float(p.o.y[p.pop_idx].sum()) for p in train)
    n_all = sum(len(p.pop_idx) for p in train)
    pos_weight = math.sqrt((n_all - n_pos) / max(n_pos, 1))
    bs = cfg["batch_size"]
    steps_per_epoch = sum(math.ceil(len(p.pop_idx) / bs) for p in train)
    total = steps_per_epoch * max_epochs
    warm = max(1, steps_per_epoch // 2)
    stop_at = fixed_epochs or max_epochs
    best, best_state, best_ep, bad, hist, step = -1.0, None, 0, 0, [], 0
    t_start = time.time()
    for ep in range(1, stop_at + 1):
        t0 = time.time()
        model.train()
        batches = [(p, b) for p in train for b in make_batches(p, bs, rng)]
        order = rng.permutation(len(batches))
        tot_loss, n_seen = 0.0, 0
        for i in order:
            p, b = batches[i]
            for gparam in opt.param_groups:
                gparam["lr"] = lr_at(step, total, warm, cfg["lr"])
            node_h = model.node_states(p.x, p.g)
            seq = p.seq_batch(b, DEV) if p.has_seq else None
            logit = model(torch.from_numpy(b).to(DEV), node_h, p.x, seq)
            y = p.y[torch.from_numpy(b).to(DEV)]
            loss = loss_fn(cfg["loss"], logit, y, pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss = tot_loss + loss.detach() * len(b)
            n_seen += len(b)
            step += 1
        rec = {"epoch": ep, "train_loss": float(tot_loss) / n_seen, "lr": lr_at(step, total, warm, cfg["lr"]),
               "sec": round(time.time() - t0, 1)}
        if val is not None:
            lv = predict(model, val, DEV)
            yv = val.o.y[val.pop_idx]
            pv = 1 / (1 + np.exp(-lv))
            rec |= {"val_ap": float(average_precision_score(yv, lv)), "val_auc": float(roc_auc_score(yv, lv)),
                    "val_loss": float(-np.mean(yv * np.log(pv + 1e-7) + (1 - yv) * np.log(1 - pv + 1e-7)))}
        hist.append(rec)
        if verbose:
            log(f"    [{arch}] ep {ep:2d} loss {rec['train_loss']:.4f}" +
                (f" val AP {rec['val_ap']:.4f} AUC {rec['val_auc']:.3f}" if val is not None else "") + f" ({rec['sec']}s)")
        if val is not None and fixed_epochs is None:
            if rec["val_ap"] > best:
                best, best_ep, bad = rec["val_ap"], ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
            if time_budget and time.time() - t_start > time_budget:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_ep = len(hist)
    return model, hist, best_ep
