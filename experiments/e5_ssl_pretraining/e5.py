"""
E5 - self-supervised (masked-bid) pre-training of the BidSeq Transformer, then fine-tuning on AMCU labels.

    python e5.py pretrain --variant main|strict --minutes 25
    python e5.py jobs --stage grid|strict|labeff|refit        (writes a job list)
    python e5.py worker --jobs jobs_X.json --worker i --n-workers k

Reuses capstone.* (SeqEncoder, CartelNet, Prepared, predict, Preprocessor, load_origin) unchanged.
Outputs go to experiments/e5_ssl_pretraining/{ckpt,runs,logs}. Scores are saved as float arrays aligned to the
population row order of each origin (no firm identifiers).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from capstone.common import FEAT, FINAL, OUT, SEED, TEST, TRAIN, VAL, log
from capstone.data import ALL, Preprocessor, load_origin, panel
from capstone.dl import DEV, Prepared, build_model, lr_at, make_batches, predict
from capstone.metrics import ap
from capstone.models import SeqEncoder, loss_fn

HERE = Path(__file__).resolve().parent
CKPT, RUNS = HERE / "ckpt", HERE / "runs"
for d in (CKPT, RUNS, HERE / "logs"):
    d.mkdir(exist_ok=True)

TUNE = {k: json.loads((OUT / "tuning" / f"{k}.json").read_text())["best_cfg"] for k in ("seq", "cartelnet")}
ENC = {k: TUNE["cartelnet"][k] for k in ("d_seq", "seq_layers", "heads")}   # encoder shape used everywhere
ALL_ORIGINS = ["2018-12-31", "2019-12-31", "2020-12-31", "2021-12-31", "2022-12-31", "2024-12-31", "2026-09-21"]
CORPUS = {"main": ALL_ORIGINS, "strict": [T for T in ALL_ORIGINS if T <= "2022-12-31"]}
MAX_EPOCHS, PATIENCE = 25, 4
MASK_P = 0.15


# ───────────────────────────── pre-training ─────────────────────────────
class MaskedBidModel(nn.Module):
    """SeqEncoder (capstone class, unchanged) + learned [MASK] vector + reconstruction heads.
    A masked token's input embedding (numeric + procedure + CPV + region) is replaced by `mask_vec`; the
    positional (recency) embedding is kept, so the model knows *where* the hidden bid sits."""

    def __init__(self, d_tok, n_cpv, n_reg, max_len, d, heads, layers, dropout):
        super().__init__()
        self.enc = SeqEncoder(d_tok, n_cpv, n_reg, max_len, d, heads, layers, dropout)
        self.mask_vec = nn.Parameter(torch.randn(d) * 0.02)
        self.trunk = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.h_num = nn.Linear(d, d_tok)
        self.h_met = nn.Linear(d, 6)
        self.h_cpv = nn.Linear(d, n_cpv + 2)
        self.h_reg = nn.Linear(d, n_reg + 2)

    def forward(self, x, c, lengths, m):
        e = self.enc
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device)
        pad = pos[None, :] >= lengths[:, None]
        tok = e.num(x) + e.e_method(c[..., 0]) + e.e_cpv(c[..., 1]) + e.e_reg(c[..., 2])
        tok = torch.where(m[..., None], self.mask_vec.to(tok.dtype).expand_as(tok), tok)
        h = e.enc(e.drop(tok + e.pos(pos)), src_key_padding_mask=pad)
        h = self.trunk(e.norm(h)[m])
        return self.h_num(h), self.h_met(h), self.h_cpv(h), self.h_reg(h)


def load_corpus(origins):
    X, C, Ls = [], [], []
    for T in origins:
        s = np.load(FEAT / f"seq_{T}.npz")
        keep = s["lengths"] > 0
        X.append(s["X"][keep]); C.append(s["C"][keep]); Ls.append(s["lengths"][keep].astype(np.int64))
        log(f"  corpus {T}: {keep.sum()} sequences, {int(s['lengths'][keep].sum())} tokens")
    return np.concatenate(X), np.concatenate(C), np.concatenate(Ls)


def pretrain(variant: str, minutes: float, lr: float = 1e-3, bs: int = 512, seed: int = SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    log(f"pretrain {variant}: corpus {CORPUS[variant]} encoder {ENC} on {DEV}")
    X, C, Ls = load_corpus(CORPUS[variant])
    n = len(Ls)
    # standardisation of numeric targets (over real tokens of the corpus)
    tokmask = np.arange(128)[None, :] < Ls[:, None]
    sub = rng.choice(n, min(n, 50000), replace=False)
    xt = X[sub][tokmask[sub]].astype(np.float32)
    mu, sd = xt.mean(0), xt.std(0) + 1e-3
    # marginal-frequency baselines for the categorical targets (CE of predicting the marginal)
    cats = C[sub][tokmask[sub]].astype(np.int64)
    base_ce = []
    for j in range(3):
        p = np.bincount(cats[:, j]) / len(cats)
        base_ce.append(float(-(p[p > 0] * np.log(p[p > 0])).sum()))
    perm = rng.permutation(n)
    n_val = int(0.02 * n)
    val_idx, tr_idx = np.sort(perm[:n_val]), perm[n_val:]
    Xg = torch.from_numpy(X).to(DEV)                       # float16 on GPU
    Cg = torch.from_numpy(C.astype(np.int64)).to(DEV)
    Lg = torch.from_numpy(Ls).to(DEV)
    mu_g, sd_g = torch.tensor(mu, device=DEV), torch.tensor(sd, device=DEV)
    vocab = json.loads((FEAT / "vocab.json").read_text())
    model = MaskedBidModel(X.shape[2], len(vocab["cpv2"]), len(vocab["region"]), 128, ENC["d_seq"], ENC["heads"],
                           ENC["seq_layers"], 0.1).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV.type == "cuda")

    def batches(idx, shuffle=True):
        key = Ls[idx] + (rng.uniform(0, 4, len(idx)) if shuffle else 0)
        out = np.array_split(idx[np.argsort(key)], math.ceil(len(idx) / bs))
        return [out[i] for i in rng.permutation(len(out))] if shuffle else out

    def step_loss(b, gen):
        bt = torch.from_numpy(b).to(DEV)
        lens = Lg[bt]
        L = int(lens.max())
        x, c = Xg[bt, :L].float(), Cg[bt, :L]
        real = torch.arange(L, device=DEV)[None, :] < lens[:, None]
        m = (torch.rand(real.shape, device=DEV, generator=gen) < MASK_P) & real
        # at least one masked token per sequence
        none = ~m.any(1)
        if none.any():
            r = (torch.rand(int(none.sum()), device=DEV, generator=gen) * lens[none]).long()
            m[none.nonzero().squeeze(1), r] = True
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            pn, pm, pc, pr = model(x, c, lens, m)
        tgt_n = (x[m] - mu_g) / sd_g
        tc = c[m]
        l_num = F.mse_loss(pn.float(), tgt_n)
        l_met = F.cross_entropy(pm.float(), tc[:, 0])
        l_cpv = F.cross_entropy(pc.float(), tc[:, 1])
        l_reg = F.cross_entropy(pr.float(), tc[:, 2])
        return l_num + l_met + l_cpv + l_reg, (l_num, l_met, l_cpv, l_reg), int(m.sum())

    @torch.no_grad()
    def evaluate():
        model.eval()
        g = torch.Generator(device=DEV); g.manual_seed(123)
        tot, n_tok = np.zeros(5), 0
        for b in batches(val_idx, shuffle=False):
            l, parts, k = step_loss(b, g)
            tot += np.array([float(l)] + [float(p) for p in parts]) * k
            n_tok += k
        model.train()
        return dict(zip(["total", "num_mse", "method_ce", "cpv_ce", "region_ce"], (tot / n_tok).tolist()))

    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    # time a probe of 100 steps to set the number of epochs within the budget
    bl = batches(tr_idx)
    steps_per_epoch = len(bl)
    t0 = time.time()
    model.train()
    for b in bl[:100]:
        l, _, _ = step_loss(b, gen)
        opt.zero_grad(set_to_none=True); scaler.scale(l * 0).backward()   # warm-up kernels, no update
    torch.cuda.synchronize() if DEV.type == "cuda" else None
    sec_step = (time.time() - t0) / 100 * 1.6   # backward+step overhead
    n_epochs = int(max(2, min(60, minutes * 60 / (sec_step * steps_per_epoch * 1.05))))
    total = n_epochs * steps_per_epoch
    warm = steps_per_epoch // 2
    log(f"  {n} sequences ({len(tr_idx)} train / {len(val_idx)} val), {steps_per_epoch} steps/epoch, "
        f"~{sec_step * steps_per_epoch:.0f}s/epoch -> {n_epochs} epochs")
    hist = {"variant": variant, "origins": CORPUS[variant], "encoder": ENC, "n_sequences": int(n),
            "n_tokens": int(Ls.sum()), "baseline": {"num_mse": 1.0, "method_ce": base_ce[0], "cpv_ce": base_ce[1],
                                                    "region_ce": base_ce[2]}, "steps": [], "epochs": []}
    hist["epochs"].append({"epoch": 0, "step": 0, "val": evaluate(), "sec": 0})
    log(f"  ep 0 val {hist['epochs'][-1]['val']}")
    step, t_start = 0, time.time()
    for ep in range(1, n_epochs + 1):
        run, nb = np.zeros(5), 0
        for b in (bl if ep == 1 else batches(tr_idx)):
            for g_ in opt.param_groups:
                g_["lr"] = lr_at(step, total, warm, lr)
            l, parts, _ = step_loss(b, gen)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            run += np.array([float(l)] + [float(p) for p in parts]); nb += 1
            step += 1
            if step % 200 == 0:
                hist["steps"].append({"step": step, "epoch_frac": step / steps_per_epoch,
                                      **dict(zip(["total", "num_mse", "method_ce", "cpv_ce", "region_ce"],
                                                 (run / nb).tolist()))})
                run, nb = np.zeros(5), 0
        v = evaluate()
        hist["epochs"].append({"epoch": ep, "step": step, "val": v, "sec": round(time.time() - t_start, 1)})
        log(f"  ep {ep}/{n_epochs} val total {v['total']:.4f} num {v['num_mse']:.4f} met {v['method_ce']:.4f} "
            f"cpv {v['cpv_ce']:.4f} reg {v['region_ce']:.4f} ({time.time() - t_start:.0f}s)")
        torch.save({"enc": model.enc.state_dict(), "full": model.state_dict(), "enc_cfg": ENC, "mu": mu, "sd": sd},
                   CKPT / f"pretrained_{variant}.pt")
        (HERE / "logs" / f"pretrain_{variant}.json").write_text(json.dumps(hist, indent=1))
        if time.time() - t_start > minutes * 60 * 1.15:
            log("  time budget reached")
            break
    hist["minutes"] = round((time.time() - t_start) / 60, 1)
    (HERE / "logs" / f"pretrain_{variant}.json").write_text(json.dumps(hist, indent=1))
    log(f"pretrain {variant} done in {hist['minutes']} min")


# ───────────────────────────── fine-tuning ─────────────────────────────
def subsample_positives(p: Prepared, frac: float, seed: int) -> np.ndarray:
    if frac >= 1:
        return p.pop_idx
    y = p.o.y[p.pop_idx]
    pos, neg = p.pop_idx[y == 1], p.pop_idx[y == 0]
    rng = np.random.default_rng(seed + int(frac * 1000))
    keep = rng.choice(pos, max(1, int(round(frac * len(pos)))), replace=False)
    return np.sort(np.r_[neg, keep])


def seq_params(model):
    """Parameters of the seq branch that pre-training produced (token embeddings + Transformer + final norm).
    The attention-pooling and length projection are not pre-trained and are never frozen."""
    e = model.seq
    return [p for mod in (e.num, e.e_method, e.e_cpv, e.e_reg, e.pos, e.enc, e.norm) for p in mod.parameters()]


def finetune(job: dict, tr: list[Prepared], va: Prepared | None, te: Prepared):
    """Copy of capstone.dl.fit with three additions: pre-trained seq-branch init, freeze-then-unfreeze,
    positive subsampling of the training origins. Same optimiser, schedule, clipping, early stopping."""
    arch, cfg, seed = job["arch"], dict(job["cfg"]), job["seed"]
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    d_tab = tr[0].x.shape[1] if tr[0].x is not None else 1
    model = build_model(arch, cfg, d_tab, True).to(DEV)
    if job["init"]:
        sd = torch.load(CKPT / f"pretrained_{job['init']}.pt", map_location=DEV, weights_only=False)["enc"]
        missing, unexpected = model.seq.load_state_dict(sd, strict=True), None
    frozen = job["freeze_epochs"] > 0
    if frozen:
        for q in seq_params(model):
            q.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    pops = [subsample_positives(p, job["pos_frac"], seed) for p in tr]
    n_pos = sum(float(p.o.y[ix].sum()) for p, ix in zip(tr, pops))
    n_all = sum(len(ix) for ix in pops)
    pos_weight = math.sqrt((n_all - n_pos) / max(n_pos, 1))
    bs = cfg["batch_size"]
    steps_per_epoch = sum(math.ceil(len(ix) / bs) for ix in pops)
    total = steps_per_epoch * MAX_EPOCHS
    warm = max(1, steps_per_epoch // 2)
    stop_at = job.get("fixed_epochs") or MAX_EPOCHS
    best, best_state, best_ep, bad, hist, step = -1.0, None, 0, 0, [], 0
    for ep in range(1, stop_at + 1):
        if frozen and ep > job["freeze_epochs"]:
            for q in seq_params(model):
                q.requires_grad_(True)
            frozen = False
        t0 = time.time()
        model.train()
        batches = []
        for p, ix in zip(tr, pops):
            full = p.pop_idx
            p.pop_idx = ix                                   # make_batches reads pop_idx
            batches += [(p, b) for b in make_batches(p, bs, rng)]
            p.pop_idx = full
        order = rng.permutation(len(batches))
        tot_loss, n_seen = 0.0, 0
        for i in order:
            p, b = batches[i]
            for g_ in opt.param_groups:
                g_["lr"] = lr_at(step, total, warm, cfg["lr"])
            node_h = model.node_states(p.x, p.g)
            seq = p.seq_batch(b, DEV) if p.has_seq else None
            bt = torch.from_numpy(b).to(DEV)
            loss = loss_fn(cfg["loss"], model(bt, node_h, p.x, seq), p.y[bt], pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss = tot_loss + loss.detach() * len(b); n_seen += len(b); step += 1
        rec = {"epoch": ep, "train_loss": float(tot_loss) / n_seen, "sec": round(time.time() - t0, 1)}
        if va is not None:
            lv = predict(model, va, DEV, chunk=1024)
            rec["val_ap"] = ap(va.o.y[va.pop_idx], lv)
        hist.append(rec)
        if va is not None and not job.get("fixed_epochs"):
            if rec["val_ap"] > best:
                best, best_ep, bad = rec["val_ap"], ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_ep = len(hist)
    out = {"job": job, "history": hist, "best_epoch": best_ep}
    if va is not None:
        sv = predict(model, va, DEV, chunk=1024)
        out["val_ap"] = ap(va.o.y[va.pop_idx], sv)
        np.save(RUNS / f"{job['id']}__val.npy", sv.astype(np.float32))
    st = predict(model, te, DEV, chunk=1024)
    np.save(RUNS / f"{job['id']}__test.npy", st.astype(np.float32))
    return out


def cfg_for(arch: str, lr: float) -> dict:
    base = TUNE["seq"] if arch == "seq" else TUNE["cartelnet"]
    return dict(base) | ENC | {"lr": lr}


def make_jobs(stage: str) -> list[dict]:
    jobs = []
    seeds = [SEED + 300 + s for s in range(3)]

    def add(arch, lr, init, freeze, seed, frac=1.0, mode="dev", fixed=None, tag=""):
        jid = (f"{mode}_{arch}_{init or 'scratch'}_lr{lr:g}_{'frz' if freeze else 'full'}_p{int(frac * 100)}"
               f"_s{seed - SEED - 300}{tag}")
        jobs.append({"id": jid, "arch": arch, "cfg": cfg_for(arch, lr), "init": init, "freeze_epochs": freeze,
                     "seed": seed, "pos_frac": frac, "mode": mode, "fixed_epochs": fixed})

    sel = json.loads((HERE / "selection.json").read_text()) if (HERE / "selection.json").exists() else None
    if stage == "scratch":
        for arch in ("cartelnet", "seq"):
            for lr in (3e-4, 1e-3):
                for s in seeds:
                    add(arch, lr, None, 0, s)
    elif stage == "pre":
        for arch in ("cartelnet", "seq"):
            for lr in (3e-4, 1e-3):
                for fz in (0, 2):
                    for s in seeds:
                        add(arch, lr, "main", fz, s)
    elif stage == "strict":
        for arch in ("cartelnet", "seq"):
            c = sel[arch]["pre"]
            for s in seeds:
                add(arch, c["lr"], "strict", c["freeze"], s)
    elif stage == "labeff":
        for s in seeds:                                   # seed-major: a partial run still covers every fraction
            for frac in (0.1, 0.25, 0.5):
                for kind in ("scratch", "pre"):
                    c = sel["seq"][kind]
                    add("seq", c["lr"], None if kind == "scratch" else "main", c["freeze"], s, frac)
    elif stage == "refit":
        for arch in ("cartelnet", "seq"):
            for kind, init in (("scratch", None), ("pre", "main")):     # strict variant: dev models only (time)
                c = sel[arch][kind]
                for s in seeds:
                    add(arch, c["lr"], init, c["freeze"], s, mode="refit", fixed=c["epochs"])
    return jobs


def worker(jobs_file: str, wi: int, nw: int):
    jobs = [j for f in jobs_file.split(",") for j in json.loads(Path(f).read_text())]
    cache = {}
    for job in jobs:
        res_f = RUNS / f"{job['id']}.json"
        if res_f.exists():
            continue
        try:                                              # atomic claim, so several workers share one queue
            os.mkdir(RUNS / f"{job['id']}.lock")
        except FileExistsError:
            continue
        key = (job["arch"], job["mode"])
        if key not in cache:
            cache.clear()
            torch.cuda.empty_cache()
            t0 = time.time()
            origins = TRAIN if job["mode"] == "dev" else FINAL
            pre = Preprocessor().fit(panel(origins), ALL)
            tr = [Prepared(load_origin(T, pre), job["arch"], True, DEV) for T in origins]
            va = Prepared(load_origin(VAL, pre), job["arch"], True, DEV) if job["mode"] == "dev" else None
            te = Prepared(load_origin(TEST, pre), job["arch"], True, DEV)
            cache[key] = (tr, va, te)
            log(f"[w{wi}] loaded {key} in {time.time() - t0:.0f}s")
        t0 = time.time()
        out = finetune(job, *cache[key])
        out["minutes"] = round((time.time() - t0) / 60, 2)
        res_f.write_text(json.dumps(out, indent=1))
        log(f"[w{wi}] {job['id']}: val AP {out.get('val_ap', float('nan')):.4f} best ep {out['best_epoch']} "
            f"({out['minutes']} min)")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("cmd")
    ap_.add_argument("--variant", default="main")
    ap_.add_argument("--minutes", type=float, default=25)
    ap_.add_argument("--stage")
    ap_.add_argument("--jobs")
    ap_.add_argument("--worker", type=int, default=0)
    ap_.add_argument("--n-workers", type=int, default=1)
    a = ap_.parse_args()
    if a.cmd == "pretrain":
        pretrain(a.variant, a.minutes)
    elif a.cmd == "jobs":
        j = make_jobs(a.stage)
        (HERE / f"jobs_{a.stage}.json").write_text(json.dumps(j, indent=1))
        print(len(j), "jobs")
    elif a.cmd == "worker":
        worker(a.jobs, a.worker, a.n_workers)
