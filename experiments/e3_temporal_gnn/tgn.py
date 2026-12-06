"""E3 step 2 (GPU): TGN-style temporal graph network over the co-bid event stream.

Components (Rossi et al. 2020, TGN; Xu et al. 2020, TGAT), implemented directly in PyTorch so that messages
are *directed* (the PyG TGNMemory passes one raw message to both endpoints, which would blur who-won):
  * memory s_i in R^M per firm, updated by a GRUCell from the mean of its messages in a batch;
  * message  m_{i<-j}(t) = MLP([s_i, s_j, e_ij(t) seen from i, phi(t - t_i^last)]), phi = TGN cosine time encoding;
  * embedding z_i(t) = TGAT-style multi-head attention of [s_i, phi(0)] over the last K neighbour events
    [s_j, e_ij, phi(t - t_ij)], then an MLP on [s_i, attn];
  * self-supervised objective: link prediction (does i co-bid with j in the next batch?) with batch-shuffled
    negatives, memory updated with the previous batch before the loss (standard TGN ordering).

Temporal discipline: pre-training uses only events <= the validation origin (2022-12-31). The frozen model then
streams all events to 2024-12-31 (memory keeps updating, no weight updates) and snapshots memory + embedding of
every node at each origin. The firm head is trained elsewhere (head.py) on those snapshots.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ORIGINS = ["2018-12-31", "2019-12-31", "2020-12-31", "2021-12-31", "2022-12-31", "2024-12-31"]
# column flip for the b -> a direction (feature layout from build_events.py)
FLIP = [1, 0, 3, 2, 5, 4, 6, 8, 7, 9, 10, 11, 12, 13, 14, 15, 16]
SIGN = torch.ones(17)
SIGN[6] = -1.0  # rank gap


def ts_of(day: str) -> float:  # end of day, UTC epoch seconds (event ts were stored the same way)
    return np.datetime64(day + "T23:59:59", "s").astype(np.int64).astype(float)


class TimeEnc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(1, d)
        with torch.no_grad():
            self.lin.weight.copy_((1.0 / 10 ** torch.linspace(0, 4, d)).view(d, 1))
            self.lin.bias.zero_()

    def forward(self, dt):  # dt in days
        return torch.cos(self.lin(dt.unsqueeze(-1)))


class TGN(nn.Module):
    def __init__(self, n, d_e=17, M=100, D=100, d_t=32, K=10, heads=2, d_msg=128):
        super().__init__()
        self.n, self.M, self.D, self.K, self.d_e, self.heads = n, M, D, K, d_e, heads
        self.tenc = TimeEnc(d_t)
        self.msg = nn.Sequential(nn.Linear(2 * M + d_e + d_t, d_msg), nn.ReLU(), nn.Linear(d_msg, d_msg))
        self.gru = nn.GRUCell(d_msg, M)
        self.q = nn.Linear(M + d_t, D)
        self.kv = nn.Linear(M + d_e + d_t, 2 * D)
        self.out = nn.Sequential(nn.Linear(M + D, D), nn.ReLU(), nn.Linear(D, D))
        self.dec = nn.Sequential(nn.Linear(2 * D, D), nn.ReLU(), nn.Linear(D, 1))
        self.cls = nn.Sequential(nn.Linear(D + M, D), nn.ReLU(), nn.Linear(D, 1))  # auxiliary firm head (joint)
        self.reset_state("cpu")

    def reset_state(self, dev):
        n, K = self.n, self.K
        self.mem = torch.zeros(n, self.M, device=dev)
        self.last = torch.zeros(n, device=dev)
        self.cnt = torch.zeros(n, device=dev)
        self.nb_id = torch.full((n, K), -1, dtype=torch.long, device=dev)
        self.nb_t = torch.zeros(n, K, device=dev)
        self.nb_x = torch.zeros(n, K, self.d_e, device=dev)
        self.ptr = torch.zeros(n, dtype=torch.long, device=dev)

    # ---- memory -------------------------------------------------------------------------------------
    def mem_update(self, s, d, t, x, mem):
        """Directed events (s <- d) with features x seen from s. Returns (nodes, new memory rows)."""
        m = self.msg(torch.cat([mem[s], mem[d], x, self.tenc(t - self.last[s])], 1))
        u, inv = torch.unique(s, return_inverse=True)
        agg = torch.zeros(len(u), m.shape[1], device=m.device).index_add_(0, inv, m)
        c = torch.zeros(len(u), device=m.device).index_add_(0, inv, torch.ones_like(t))
        agg = agg / c.unsqueeze(1)
        return u, self.gru(agg, mem[u]), inv, c

    @torch.no_grad()
    def commit(self, s, d, t, x, u, new):
        self.mem[u] = new.detach()
        tmax = torch.zeros(len(u), device=t.device).scatter_reduce_(0, torch.searchsorted(u, s), t, "amax",
                                                                     include_self=False)
        self.last[u] = tmax
        self.cnt.index_add_(0, s, torch.ones_like(t))
        # neighbour ring buffer: keep each source's last K events of this batch (events are time-sorted)
        o = torch.argsort(s, stable=True)
        s, d, t, x = s[o], d[o], t[o], x[o]
        uu, cc = torch.unique_consecutive(s, return_counts=True)
        start = torch.repeat_interleave(torch.cumsum(cc, 0) - cc, cc)
        j = torch.arange(len(s), device=s.device) - start
        ccr = torch.repeat_interleave(cc, cc)
        keep = j >= ccr - self.K
        s, d, t, x, j, ccr = s[keep], d[keep], t[keep], x[keep], j[keep], ccr[keep]
        slot = (self.ptr[s] + j - (ccr - self.K).clamp(min=0)) % self.K
        self.nb_id[s, slot], self.nb_t[s, slot], self.nb_x[s, slot] = d, t, x
        self.ptr[uu] = (self.ptr[uu] + cc.clamp(max=self.K)) % self.K

    # ---- embedding ----------------------------------------------------------------------------------
    def embed(self, nodes, t, mem, return_attn=False):
        B, K, H = len(nodes), self.K, self.heads
        q = self.q(torch.cat([mem[nodes], self.tenc(torch.zeros_like(t))], 1)).view(B, H, -1)
        nid = self.nb_id[nodes]
        valid = nid >= 0
        nm = mem[nid.clamp(min=0)]
        dt = (t.unsqueeze(1) - self.nb_t[nodes]).clamp(min=0)
        kv = self.kv(torch.cat([nm, self.nb_x[nodes], self.tenc(dt)], 2)).view(B, K, 2, H, -1)
        k, v = kv[:, :, 0], kv[:, :, 1]                                       # B,K,H,dh
        sc = torch.einsum("bhd,bkhd->bhk", q, k) / math.sqrt(q.shape[-1])
        sc = sc.masked_fill(~valid.unsqueeze(1), -1e9)
        a = torch.softmax(sc, -1) * valid.unsqueeze(1).float()
        att = torch.einsum("bhk,bkhd->bhd", a, v).reshape(B, -1)
        z = self.out(torch.cat([mem[nodes], att], 1))
        return (z, a.mean(1)) if return_attn else z

    def link_logit(self, za, zb):
        return self.dec(torch.cat([za, zb], 1)).squeeze(1) + self.dec(torch.cat([zb, za], 1)).squeeze(1)


def directed(src, dst, t, x, sign, flip):
    """Both directions of an undirected batch: (s <- d) with features seen from s."""
    xb = x[:, flip] * sign
    return torch.cat([src, dst]), torch.cat([dst, src]), torch.cat([t, t]), torch.cat([x, xb])


def batches(n_ev, ts_np, B, cut_ts):
    """Event index ranges of size <= B that never straddle a cut time."""
    cuts = sorted(set(int(np.searchsorted(ts_np, c, side="right")) for c in cut_ts) | {n_ev})
    i = 0
    for c in cuts:
        while i < c:
            j = min(i + B, c)
            yield i, j
            i = j


def run_stream(model, E, lo, hi, B, train, opt=None, cut_ts=(), on_cut=None, log=None, max_sec=None):
    dev = E["t"].device
    model.reset_state(dev)
    sign, flip = SIGN.to(dev), torch.tensor(FLIP, device=dev)
    pend = None
    tot, nb, t0 = 0.0, 0, time.time()
    ts_np = E["ts_np"][lo:hi]
    cut_idx = {lo + int(np.searchsorted(ts_np, c, side="right")): c for c in cut_ts}
    for i, j in batches(hi - lo, ts_np, B, cut_ts):
        i, j = i + lo, j + lo
        if i in cut_idx and on_cut is not None:          # all events <= cut processed: flush and snapshot
            if pend is not None:
                with torch.no_grad():
                    u, new, _, _ = model.mem_update(*pend, model.mem)
                    model.commit(*pend, u, new)
                pend = None
            on_cut(cut_idx[i])
        src, dst, t, x = E["src"][i:j], E["dst"][i:j], E["t"][i:j], E["x"][i:j].float()
        with torch.set_grad_enabled(train):
            mem = model.mem
            if pend is not None:
                u, new, _, _ = model.mem_update(*pend, model.mem)
                mem = model.mem.index_put((u,), new)
            if train:
                perm = torch.randint(0, j - i, (j - i,), device=dev)
                neg = torch.where(torch.rand(j - i, device=dev) < 0.5, dst[perm], src[perm])
                nodes = torch.cat([src, dst, neg])
                tt = torch.cat([t, t, t])
                z = model.embed(nodes, tt, mem)
                zs, zd, zn = z.split(j - i)
                pos, negl = model.link_logit(zs, zd), model.link_logit(zs, zn)
                loss = F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos)) + \
                    F.binary_cross_entropy_with_logits(negl, torch.zeros_like(negl))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item()
                nb += 1
            if pend is not None:
                model.commit(*pend, u, new)
        pend = directed(src, dst, t, x, sign, flip)
        if log is not None and train and nb % 500 == 0:
            log({"step": nb, "loss": tot / nb, "sec": time.time() - t0, "t_day": float(t[-1])})
        if max_sec is not None and time.time() - t0 > max_sec:
            break
    if pend is not None:
        with torch.no_grad():
            u, new, _, _ = model.mem_update(*pend, model.mem)
            model.commit(*pend, u, new)
    hi_ts = E["ts_np"][hi - 1]
    for c in cut_ts:                                        # cuts at/after the end of the range
        if c >= hi_ts and on_cut is not None and c not in getattr(on_cut, "done", set()):
            on_cut(c)
    return tot / max(nb, 1)


@torch.no_grad()
def link_eval(model, E, lo, hi, B):
    """Held-out link prediction AP on events (lo, hi] streamed after a warm memory (no weight updates)."""
    from sklearn.metrics import average_precision_score
    dev = E["t"].device
    sign, flip = SIGN.to(dev), torch.tensor(FLIP, device=dev)
    ys, ss = [], []
    pend = None
    g = torch.Generator(device=dev).manual_seed(0)
    for i in range(lo, hi, B):
        j = min(i + B, hi)
        src, dst, t, x = E["src"][i:j], E["dst"][i:j], E["t"][i:j], E["x"][i:j].float()
        mem = model.mem
        if pend is not None:
            u, new, _, _ = model.mem_update(*pend, model.mem)
            mem = model.mem.index_put((u,), new)
        perm = torch.randint(0, j - i, (j - i,), device=dev, generator=g)
        neg = dst[perm]
        z = model.embed(torch.cat([src, dst, neg]), torch.cat([t, t, t]), mem)
        zs, zd, zn = z.split(j - i)
        ss += [model.link_logit(zs, zd).cpu(), model.link_logit(zs, zn).cpu()]
        ys += [torch.ones(j - i), torch.zeros(j - i)]
        if pend is not None:
            model.commit(*pend, u, new)
        pend = directed(src, dst, t, x, sign, flip)
    return float(average_precision_score(torch.cat(ys).numpy(), torch.cat(ss).numpy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/events.npz")
    ap.add_argument("--out", default="out")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--M", type=int, default=100)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_sec", type=float, default=1e9, help="time budget per epoch")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N events only")
    ap.add_argument("--sup", default="", help="npz with <T>__nid/<T>__y for train origins: joint supervised steps")
    ap.add_argument("--sup_steps", type=int, default=40)
    ap.add_argument("--sup_w", type=float, default=1.0)
    ap.add_argument("--load", default="", help="checkpoint: skip training, only run the frozen snapshot pass")
    ap.add_argument("--track", default="", help="npy of node ids whose monthly memory/emb/attention is saved")
    a = ap.parse_args()
    torch.manual_seed(20261119)
    np.random.seed(20261119)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.jsonl", "a")

    def log(d):
        d["time"] = time.strftime("%H:%M:%S")
        print(json.dumps(d), flush=True)
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    z = np.load(a.events)
    n_ev = len(z["ts"]) if not a.limit else a.limit
    ts_np = z["ts"][:n_ev]
    t0 = ts_np[0]
    n_nodes = int(max(z["src"].max(), z["dst"].max())) + 1
    E = {"ts_np": ts_np, "src": torch.from_numpy(z["src"][:n_ev].astype(np.int64)).to(dev),
         "dst": torch.from_numpy(z["dst"][:n_ev].astype(np.int64)).to(dev),
         "t": torch.from_numpy(((ts_np - t0) / 86400.0).astype(np.float32)).to(dev),
         "x": torch.from_numpy(z["x"][:n_ev]).to(dev)}
    day = lambda s: float((ts_of(s) - t0) / 86400.0)
    val_cut = int(np.searchsorted(ts_np, ts_of("2022-12-31"), side="right"))
    tr_cut = int(np.searchsorted(ts_np, ts_of("2021-12-31"), side="right"))   # link-pred holdout = 2022 events
    log({"n_events": n_ev, "n_nodes": n_nodes, "pretrain_events": val_cut, "dev": str(dev), **vars(a)})

    model = TGN(n_nodes, M=a.M, D=a.M, K=a.K).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    track = torch.from_numpy(np.load(a.track)).long().to(dev) if a.track else None

    def snapshot_all(tag_ep):
        """Frozen pass over the whole stream; snapshot every node at each origin; monthly tracking."""
        model.eval()
        snaps = {}
        months = [str(np.datetime64(m, "D") - 1) for m in np.arange("2016-02", "2025-01", dtype="datetime64[M]")]
        cut_list = sorted(set([ts_of(o) for o in ORIGINS] + ([ts_of(m) for m in months] if track is not None else [])))
        traj = {"month": [], "mem": [], "emb": [], "attn": [], "nb_x": [], "nb_valid": [], "norm_all": []}
        origin_ts = {ts_of(o): o for o in ORIGINS}

        def on_cut(c):
            on_cut.done.add(c)
            tday = torch.tensor(float((c - t0) / 86400.0), device=dev)
            if c in origin_ts:
                zs = []
                for k in range(0, n_nodes, 20000):
                    nodes = torch.arange(k, min(k + 20000, n_nodes), device=dev)
                    zs.append(model.embed(nodes, tday.expand(len(nodes)), model.mem).cpu())
                snaps[origin_ts[c]] = dict(mem=model.mem.cpu().numpy().astype(np.float16),
                                           emb=torch.cat(zs).numpy().astype(np.float16),
                                           dt_last=(tday - model.last).cpu().numpy() * (model.cnt > 0).cpu().numpy(),
                                           cnt=model.cnt.cpu().numpy())
            if track is not None:
                zt, at = model.embed(track, tday.expand(len(track)), model.mem, return_attn=True)
                traj["month"].append(str(np.datetime64(int(c), "s"))[:10])
                traj["mem"].append(model.mem[track].cpu().numpy().astype(np.float16))
                traj["emb"].append(zt.cpu().numpy().astype(np.float16))
                traj["attn"].append(at.cpu().numpy().astype(np.float16))
                traj["nb_x"].append(model.nb_x[track].cpu().numpy().astype(np.float16))
                traj["nb_valid"].append((model.nb_id[track] >= 0).cpu().numpy())
                traj["norm_all"].append(model.mem.norm(dim=1).cpu().numpy().astype(np.float16))
        on_cut.done = set()
        with torch.no_grad():
            run_stream(model, E, 0, n_ev, a.B, train=False, cut_ts=cut_list, on_cut=on_cut)
        flat = {f"{o}__{k}": v for o, d in snaps.items() for k, v in d.items()}
        np.savez(out / f"snap_{tag_ep}.npz", **flat)
        if track is not None:
            np.savez(out / f"traj_{tag_ep}.npz", track=track.cpu().numpy(), month=np.array(traj["month"]),
                     **{k: np.stack(v) for k, v in traj.items() if k != "month"})
        model.train()
        return sorted(snaps)

    sup = dict(np.load(a.sup)) if a.sup else None
    sup_ts = {ts_of(T): T for T in ["2018-12-31", "2019-12-31", "2020-12-31"]} if sup else {}

    def sup_cut(c):
        """Joint step: at a training origin (memory holds every event <= T), fit the embedding module and an
        auxiliary firm head to the T+2y labels with the memory as input."""
        T = sup_ts[c]
        nid = torch.from_numpy(sup[f"{T}__nid"]).long().to(dev)
        y = torch.from_numpy(sup[f"{T}__y"]).float().to(dev)
        pos, negi = torch.nonzero(y > 0).squeeze(1), torch.nonzero(y == 0).squeeze(1)
        tday = torch.tensor(float((c - t0) / 86400.0), device=dev)
        tot = 0.0
        for _ in range(a.sup_steps):
            idx = torch.cat([pos[torch.randint(0, len(pos), (256,), device=dev)],
                             negi[torch.randint(0, len(negi), (1792,), device=dev)]])
            nodes = nid[idx]
            z = model.embed(nodes, tday.expand(len(nodes)), model.mem)
            logit = model.cls(torch.cat([z, model.mem[nodes]], 1)).squeeze(1)
            loss = a.sup_w * F.binary_cross_entropy_with_logits(logit, y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        log({"epoch": ep, "sup_origin": T, "sup_loss": tot / a.sup_steps})

    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=dev))
        log({"loaded": a.load, "snapshot_origins": snapshot_all("loaded")})
        return
    for ep in range(1, a.epochs + 1):
        t1 = time.time()
        model.train()
        loss = run_stream(model, E, 0, min(tr_cut, n_ev), a.B, train=True, opt=opt,
                          log=lambda d: log({"epoch": ep, **d}), max_sec=a.max_sec,
                          cut_ts=list(sup_ts), on_cut=sup_cut if sup else None)
        # held-out 2022 link prediction: continue the warm memory through 2022 without weight updates
        model.eval()
        lp_ap = link_eval(model, E, min(tr_cut, n_ev), min(val_cut, n_ev), a.B)
        log({"epoch": ep, "train_loss": loss, "val_link_ap_2022": lp_ap, "epoch_sec": time.time() - t1})
        torch.save(model.state_dict(), out / f"model_ep{ep}.pt")
        t2 = time.time()
        got = snapshot_all(f"ep{ep}")
        log({"epoch": ep, "snapshot_origins": got, "snapshot_sec": time.time() - t2})
    log({"done": True})


if __name__ == "__main__":
    main()
