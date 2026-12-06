"""
E7 - Survival / time-to-sanction with deep discrete-time hazard models.

Firm i at origin T (population: seed_sanctioned == 0). Time axis = quarters after T, up to the label-window end E
(train 2018-20: T+2y = 8 quarters; val 2022 -> 2024-12-31 = 8 quarters; test 2024 -> 2026-09-21 = 7 quarters, the
last one partial: 83 days). Event = first AMCU bid-rigging decision after T (`first_post`), censoring at E only
(administrative censoring: every firm is followed to E, so no IPCW is needed for the Brier score).

Models (all output a per-quarter hazard h_ik, S_i(k) = prod_{j<=k} (1 - h_ij)):
  lh_glm     logistic-hazard GLM: logit h_ik = a_k + x_i'b (proportional odds), L2 via weight decay
  cox        Cox PH, Breslow partial likelihood in torch (day-level times), L2 penalty, Breslow baseline hazard
  lh_mlp     Nnet-survival logistic hazard: capstone TabEncoder trunk -> head with K per-interval logits
  lh_tabseq  same, trunk = tabular MLP + BidSeq Transformer branch (capstone CartelNet `tabseq` architecture)

Stages:  tune  -> random search on validation C-td (train origins 2018-20, early stop on val 2022)
         final -> dev seeds (val scores) + refit on 2018-22 for the median best epoch, test scored once
Predictions are saved row-aligned to population(T) (no identifiers); `evaluate.py` computes metrics/figures.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from capstone.common import FINAL, SEED, TEST, TRAIN, VAL, label_end, log  # noqa: E402
from capstone.data import ALL, Preprocessor, load_origin, panel  # noqa: E402
from capstone.dl import DEV, Prepared, build_model, lr_at, make_batches  # noqa: E402

OUT = HERE / "preds"
LOGS = HERE / "logs"
OUT.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)
KMAX = 8


# ----------------------------------------------------------------------------------------------- survival data
def quarter_edges(T: str) -> list[pd.Timestamp]:
    T_, E_ = pd.Timestamp(T), pd.Timestamp(label_end(T))
    edges = [T_]
    k = 1
    while True:
        e = T_ + pd.DateOffset(months=3 * k)
        if e >= E_:
            edges.append(E_)
            break
        edges.append(e)
        k += 1
    return edges


def surv_targets(frame: pd.DataFrame, T: str) -> dict:
    """Per-firm (all rows of frame): event interval (0-based, -1 = censored), duration in intervals, day time."""
    edges = quarter_edges(T)
    K = len(edges) - 1
    fp = pd.to_datetime(frame.first_post)
    ev_mask = (frame.y.to_numpy() == 1) & fp.notna().to_numpy()
    k = np.full(len(frame), -1, np.int64)
    k[ev_mask] = np.searchsorted(np.array(edges[1:], dtype="datetime64[ns]"),
                                 fp[ev_mask].to_numpy(dtype="datetime64[ns]"), side="left")
    assert (k[ev_mask] < K).all() and (k[ev_mask] >= 0).all()
    dur = np.where(k >= 0, k + 1, K)
    T_ = pd.Timestamp(T)
    days = np.where(ev_mask, (fp - T_).dt.days.fillna(0).to_numpy(), (edges[-1] - T_).days).astype(np.float64)
    edge_days = np.array([(e - T_).days for e in edges[1:]], np.float64)
    return {"K": K, "event_k": k, "dur": dur, "event": ev_mask.astype(np.float32), "days": days,
            "edge_days": edge_days}


# --------------------------------------------------------------------------------------------------- metrics
def ctd_antolini(event_k: np.ndarray, S: np.ndarray) -> float:
    """Antolini time-dependent concordance for discrete times. S: (n, K) survival at the END of interval k.
    Pair (i, j) comparable if i has the event in interval k_i and j is still event-free after k_i
    (event later or censored at the window end). Concordant if S_i(k_i) < S_j(k_i); ties count 1/2."""
    n, K = S.shape
    t = np.where(event_k >= 0, event_k, K + 1)          # censored = beyond the last interval
    num = den = 0.0
    for k in range(K):
        ev = np.flatnonzero(event_k == k)
        if len(ev) == 0:
            continue
        later = np.sort(S[t > k, k])
        if len(later) == 0:
            continue
        si = S[ev, k]
        gt = len(later) - np.searchsorted(later, si, side="right")   # S_j > S_i  -> concordant
        eq = np.searchsorted(later, si, side="right") - np.searchsorted(later, si, side="left")
        num += gt.sum() + 0.5 * eq.sum()
        den += len(ev) * len(later)
    return num / den if den else float("nan")


def integrated_brier(event_k: np.ndarray, S: np.ndarray, widths: np.ndarray) -> float:
    """IBS over the window, interval-length weighted. Censoring is administrative at the window end, so the
    status 1{T <= t_k} is known for every firm at every edge and no IPCW weights are needed."""
    K = S.shape[1]
    occurred = (event_k[:, None] >= 0) & (event_k[:, None] <= np.arange(K)[None, :])
    bs = ((occurred.astype(float) - (1 - S)) ** 2).mean(0)
    return float((bs * widths).sum() / widths.sum())


# ------------------------------------------------------------------------------------------------------ models
class LinHazard(nn.Module):
    """Discrete-time logistic-hazard GLM: logit h_k = a_k + x'b. Same call signature as CartelNet."""
    branches = ("tab",)

    def __init__(self, d: int, K: int = KMAX):
        super().__init__()
        self.lin = nn.Linear(d, 1, bias=False)
        self.a = nn.Parameter(torch.full((K,), -6.0))

    def node_states(self, x_all, g):
        return None

    def forward(self, idx, node_h=None, x_all=None, seq=None):
        return self.lin(x_all[idx]) + self.a[None, :]


def hazard_net(arch: str, cfg: dict, d_tab: int):
    """Capstone CartelNet (shared trunk) with the 1-logit head replaced by KMAX per-interval hazard logits."""
    if arch == "glm":
        return LinHazard(d_tab)
    m = build_model(arch, cfg, d_tab)
    last = m.head[-1]
    m.head[-1] = nn.Linear(last.in_features, KMAX)
    with torch.no_grad():
        m.head[-1].bias.fill_(-6.0)                    # quarterly base hazard ~ 0.25%
    return m


class SurvPrepared:
    """capstone.dl.Prepared + survival targets for the population rows."""

    def __init__(self, p: Prepared):
        self.p = p
        st = surv_targets(p.o.frame, p.T)
        self.st = st
        self.K = st["K"]
        self.dur = torch.from_numpy(st["dur"]).to(DEV)
        self.evk = torch.from_numpy(st["event_k"]).to(DEV)

    @property
    def pop_idx(self):
        return self.p.pop_idx


def nll(logits, dur, evk):
    K = logits.shape[1]
    j = torch.arange(K, device=logits.device)[None, :]
    mask = (j < dur[:, None]).float()
    tgt = (j == evk[:, None]).float()
    l = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    return (l * mask).sum(1).mean()


@torch.no_grad()
def predict_surv(model, sp: SurvPrepared, chunk: int = 4096) -> np.ndarray:
    """Survival matrix (n_pop, K_T) at the end of each interval."""
    model.eval()
    p = sp.p
    idx = p.pop_idx
    node_h = model.node_states(p.x, p.g)
    order = np.argsort(p.o.lengths[idx], kind="stable") if p.has_seq else np.arange(len(idx))
    outs = []
    for s in range(0, len(idx), chunk):
        b = idx[order[s:s + chunk]]
        seq = p.seq_batch(b, DEV) if p.has_seq else None
        outs.append(model(torch.from_numpy(b).to(DEV), node_h, p.x, seq).float().cpu().numpy())
    lg = np.empty((len(idx), KMAX), np.float32)
    lg[order] = np.concatenate(outs)
    h = 1 / (1 + np.exp(-lg[:, :sp.K].astype(np.float64)))
    return np.cumprod(1 - h, axis=1)


def fit_hazard(arch, cfg, train: list[SurvPrepared], val: SurvPrepared | None, seed, max_epochs, patience=4,
               fixed_epochs=None, time_budget=None, verbose=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    d_tab = train[0].p.x.shape[1]
    model = hazard_net(arch, cfg, d_tab).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    spe = sum(math.ceil(len(s.pop_idx) / bs) for s in train)
    total, warm = spe * max_epochs, max(1, spe // 2)
    stop_at = fixed_epochs or max_epochs
    best, best_state, best_ep, bad, hist, step = -1.0, None, 0, 0, [], 0
    t_start = time.time()
    for ep in range(1, stop_at + 1):
        t0 = time.time()
        model.train()
        batches = [(s, b) for s in train for b in make_batches(s.p, bs, rng)]
        tot, n_seen = 0.0, 0
        for i in rng.permutation(len(batches)):
            s, b = batches[i]
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, total, warm, cfg["lr"])
            node_h = model.node_states(s.p.x, s.p.g)
            seq = s.p.seq_batch(b, DEV) if s.p.has_seq else None
            bt = torch.from_numpy(b).to(DEV)
            logits = model(bt, node_h, s.p.x, seq)
            loss = nll(logits, s.dur[bt], s.evk[bt])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot = tot + loss.detach() * len(b)
            n_seen += len(b)
            step += 1
        rec = {"epoch": ep, "train_nll": float(tot) / n_seen, "sec": round(time.time() - t0, 1)}
        if val is not None:
            S = predict_surv(model, val)
            ek = val.st["event_k"][val.pop_idx]
            rec["val_ctd"] = ctd_antolini(ek, S)
            rec["val_ibs"] = integrated_brier(ek, S, np.diff(np.r_[0, val.st["edge_days"]]))
        hist.append(rec)
        if verbose:
            log(f"    [{arch}] ep {ep:2d} nll {rec['train_nll']:.4f}" +
                (f" val C-td {rec['val_ctd']:.4f} IBS {rec['val_ibs']:.5f}" if val is not None else "") +
                f" ({rec['sec']}s)")
        if val is not None and fixed_epochs is None:
            if rec["val_ctd"] > best:
                best, best_ep, bad = rec["val_ctd"], ep, 0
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


# ---------------------------------------------------------------------------------------------------- Cox PH
def fit_cox(Xs: list[np.ndarray], sts: list[dict], lam: float, iters: int = 300):
    """Breslow partial likelihood, time = days since origin (origins pooled), L2 penalty lam * ||b||^2 / 2.
    Full-batch L-BFGS on GPU. Returns (beta, baseline cumulative hazard function)."""
    X = torch.from_numpy(np.vstack(Xs)).double().to(DEV)
    t = np.concatenate([s["days"] for s in sts])
    d = np.concatenate([s["event"] for s in sts]).astype(np.float64)
    o = np.argsort(-t, kind="stable")                  # descending time
    t_s = t[o]
    # for each sorted position, the last position with the same time (risk set = all with time >= t)
    last = np.searchsorted(-t_s, -t_s, side="right") - 1
    Xo = X[torch.from_numpy(o).to(DEV)]
    do = torch.from_numpy(d[o]).to(DEV)
    lasti = torch.from_numpy(last).to(DEV)
    n_ev = float(d.sum())
    beta = torch.zeros(X.shape[1], dtype=torch.float64, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([beta], lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-9,
                            tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        eta = Xo @ beta
        lse = torch.logcumsumexp(eta, 0)[lasti]
        loss = -((eta - lse) * do).sum() / n_ev + 0.5 * lam * (beta ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    b = beta.detach()
    eta = (X @ b).cpu().numpy()
    # Breslow baseline hazard at each distinct event time
    ev_t = np.unique(t[d == 1])
    risk = np.exp(eta)
    order = np.argsort(t)
    ts, rs = t[order], risk[order]
    csum_from_end = np.cumsum(rs[::-1])[::-1]
    pos = np.searchsorted(ts, ev_t, side="left")
    denom = csum_from_end[pos]
    dk = np.array([((t == u) & (d == 1)).sum() for u in ev_t])
    H0 = np.cumsum(dk / denom)

    def H(days):
        i = np.searchsorted(ev_t, days, side="right") - 1
        return np.where(i >= 0, H0[np.clip(i, 0, None)], 0.0)

    return b.cpu().numpy(), H


def cox_surv(X, beta, H, edge_days):
    eta = X.astype(np.float64) @ beta
    return np.exp(-H(edge_days)[None, :] * np.exp(eta)[:, None])


# ------------------------------------------------------------------------------------------------------ setup
DEFAULT = {"hidden": 128, "d_seq": 64, "seq_layers": 2, "heads": 4, "gnn_layers": 2, "conv": "rgcn",
           "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 512, "loss": "nll"}
ARCH_OF = {"lh_glm": "glm", "lh_mlp": "mlp", "lh_tabseq": "tabseq", "lh_cartelnet": "cartelnet"}


def prep(arch_key: str, origins: list[str], extra: list[str]):
    """Preprocessor fitted on `origins` population (capstone rule); returns SurvPrepared for origins + extra."""
    arch = ARCH_OF.get(arch_key, "mlp")
    pre = Preprocessor().fit(panel(origins), ALL)
    cap_arch = "mlp" if arch == "glm" else arch
    out = {T: SurvPrepared(Prepared(load_origin(T, pre), cap_arch, True, DEV)) for T in origins + extra}
    return out


def capstone_cfg() -> dict:
    p = HERE / "capstone_tuning"          # copy of outputs/tuning/*.json (read-only input)
    out = {}
    for f in p.glob("*.json"):
        out[f.stem] = json.loads(f.read_text())
    return out


def sample(key, rng) -> dict:
    cfg = dict(DEFAULT)
    cfg["lr"] = float(10 ** rng.uniform(np.log10(2e-4), np.log10(3e-3)))
    cfg["weight_decay"] = float(rng.choice([1e-5, 1e-4, 1e-3, 1e-2, 3e-2]))
    cfg["batch_size"] = int(rng.choice([256, 512, 1024]))
    if key == "lh_glm":
        cfg["weight_decay"] = float(rng.choice([0.0, 1e-4, 1e-3, 1e-2, 1e-1, 0.3]))
        cfg["batch_size"] = int(rng.choice([1024, 4096]))
        cfg["lr"] = float(10 ** rng.uniform(np.log10(2e-3), np.log10(3e-2)))
    else:
        cfg["hidden"] = int(rng.choice([64, 128, 256]))
        cfg["dropout"] = float(rng.choice([0.1, 0.2, 0.3, 0.4]))
    return cfg


def tune(keys: list[str], trials: dict):
    for key in keys:
        res = {}
        res_path = LOGS / f"tune_{key}.json"
        log(f"tune {key} on {DEV}")
        if key == "cox":
            d = prep("lh_mlp", TRAIN, [VAL])
            Xs = [d[T].p.o.x[d[T].pop_idx] for T in TRAIN]
            sts = [{k: (v[d[T].pop_idx] if isinstance(v, np.ndarray) and v.shape[0] == len(d[T].p.o.frame) else v)
                    for k, v in d[T].st.items()} for T in TRAIN]
            va = d[VAL]
            rows = []
            for lam in [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
                beta, H = fit_cox(Xs, sts, lam)
                S = cox_surv(va.p.o.x[va.pop_idx], beta, H, va.st["edge_days"])
                ek = va.st["event_k"][va.pop_idx]
                rows.append({"lam": lam, "val_ctd": ctd_antolini(ek, S),
                             "val_ibs": integrated_brier(ek, S, np.diff(np.r_[0, va.st["edge_days"]]))})
                log(f"  cox lam={lam}: {rows[-1]}")
            best = max(rows, key=lambda r: r["val_ctd"])
            res["cox"] = {"trials": rows, "best": best}
        else:
            arch = ARCH_OF[key]
            d = prep(key, TRAIN, [VAL])
            tr, va = [d[T] for T in TRAIN], d[VAL]
            rng = np.random.default_rng(SEED + sum(map(ord, key)))
            base = dict(DEFAULT) | ({"lr": 1e-2, "batch_size": 4096, "weight_decay": 1e-3} if key == "lh_glm" else {})
            if key == "lh_mlp" and capstone_cfg().get("mlp"):
                cc = capstone_cfg()["mlp"]["best_cfg"]
                base = dict(DEFAULT) | {k: cc[k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch_size")}
            if key in ("lh_tabseq", "lh_cartelnet"):
                cc = capstone_cfg().get("cartelnet", {}).get("best_cfg")
                if cc:
                    base = dict(DEFAULT) | {k: cc[k] for k in ("hidden", "d_seq", "seq_layers", "heads", "dropout",
                                                              "weight_decay", "batch_size", "lr") if k in cc}
                    base["loss"] = "nll"
            rows = []
            for t in range(trials[key]):
                if key == "lh_tabseq":     # small grid around the capstone CartelNet configuration
                    cfg = dict(base) | [{}, {"lr": 5e-4, "dropout": 0.3}, {"lr": 2e-3, "dropout": 0.2},
                                        {"lr": 1e-3, "dropout": 0.1}, {"lr": 3e-4, "weight_decay": 1e-2},
                                        {"lr": 5e-4, "dropout": 0.4, "weight_decay": 1e-3},
                                        {"lr": 3e-4, "batch_size": 512, "dropout": 0.3}][t % 7]
                elif key == "lh_cartelnet":  # capstone CartelNet config, then lower lr / more dropout / more decay
                    cfg = dict(base) | [{}, {"lr": 5e-4, "dropout": 0.3}, {"lr": 3e-4, "weight_decay": 1e-2},
                                        {"lr": 1e-3, "dropout": 0.4, "weight_decay": 1e-3}][t % 4]
                else:
                    cfg = dict(base) if t == 0 else sample(key, rng)
                t0 = time.time()
                _, hist, ep = fit_hazard(arch, cfg, tr, va, SEED + t, 30, 4, verbose=False,
                                         time_budget=900 if key in ("lh_tabseq", "lh_cartelnet") else 600)
                bh = max(hist, key=lambda h: h["val_ctd"])
                rows.append({"trial": t, "cfg": cfg, "val_ctd": bh["val_ctd"], "val_ibs": bh["val_ibs"],
                             "best_epoch": ep, "epochs_run": len(hist), "minutes": round((time.time() - t0) / 60, 1)})
                log(f"  {key} trial {t}: C-td {bh['val_ctd']:.4f} IBS {bh['val_ibs']:.5f} ep {ep}/{len(hist)} "
                    f"({rows[-1]['minutes']} min) {json.dumps(cfg)}")
                (LOGS / f"hist_{key}_t{t}.json").write_text(json.dumps(hist))
            res[key] = {"trials": rows, "best": max(rows, key=lambda r: r["val_ctd"])}
            del d, tr, va
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        res_path.write_text(json.dumps(res, indent=1))


def save_pred(name: str, split: str, S: np.ndarray):
    np.save(OUT / f"{split}__{name}.npy", S.astype(np.float32))


def final(keys: list[str]):
    for key in keys:
        res = json.loads((LOGS / f"tune_{key}.json").read_text())
        summ_path, summ = LOGS / f"final_{key}.json", {}
        t0 = time.time()
        log(f"final {key}")
        if key == "cox":
            lam = res["cox"]["best"]["lam"]
            for split, origins, targets in (("dev", TRAIN, [VAL, TEST]), ("fin", FINAL, [TEST])):
                d = prep("lh_mlp", origins, [T for T in targets if T not in origins])
                Xs = [d[T].p.o.x[d[T].pop_idx] for T in origins]
                sts = [{k: (v[d[T].pop_idx] if isinstance(v, np.ndarray) and v.shape[0] == len(d[T].p.o.frame)
                            else v) for k, v in d[T].st.items()} for T in origins]
                beta, H = fit_cox(Xs, sts, lam)
                for T in targets:
                    S = cox_surv(d[T].p.o.x[d[T].pop_idx], beta, H, d[T].st["edge_days"])
                    tag = {VAL: "val", TEST: "testdev" if split == "dev" else "test"}[T]
                    save_pred("cox", tag, S)
            summ["cox"] = {"lam": lam, "minutes": round((time.time() - t0) / 60, 1)}
        else:
            arch, cfg = ARCH_OF[key], res[key]["best"]["cfg"]
            n_dev, n_fin = 3, 3
            d = prep(key, TRAIN, [VAL, TEST])
            tr, va, te = [d[T] for T in TRAIN], d[VAL], d[TEST]
            vs, tds, eps = [], [], []
            for s in range(n_dev):
                m, hist, ep = fit_hazard(arch, cfg, tr, va, SEED + 100 + s, 30, 4, verbose=False,
                                         time_budget=1200)
                vs.append(predict_surv(m, va))
                tds.append(predict_surv(m, te))
                eps.append(ep)
                log(f"  dev seed {s}: val C-td {ctd_antolini(va.st['event_k'][va.pop_idx], vs[-1]):.4f} ep {ep}")
            save_pred(key, "val", np.mean(vs, 0))
            save_pred(key, "testdev", np.mean(tds, 0))
            del d, tr, va, te
            n_ep = max(1, int(np.median(eps)))
            d = prep(key, FINAL, [TEST])
            fi, te = [d[T] for T in FINAL], d[TEST]
            ts = []
            for s in range(n_fin):
                m, _, _ = fit_hazard(arch, cfg, fi, None, SEED + 200 + s, 30, fixed_epochs=n_ep, verbose=False)
                ts.append(predict_surv(m, te))
                log(f"  final seed {s} done ({n_ep} epochs)")
            save_pred(key, "test", np.mean(ts, 0))
            summ[key] = {"cfg": cfg, "dev_best_epochs": eps, "final_epochs": n_ep, "n_dev": n_dev, "n_final": n_fin,
                         "params": int(sum(p.numel() for p in m.parameters())),
                         "minutes": round((time.time() - t0) / 60, 1)}
            del d, fi, te
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        summ_path.write_text(json.dumps(summ, indent=1))
        log(f"final {key} done in {round((time.time() - t0) / 60, 1)} min")


if __name__ == "__main__":
    stage, keys = sys.argv[1], sys.argv[2].split(",")
    if stage == "tune":
        trials = {"lh_glm": 6, "lh_mlp": 12, "lh_tabseq": 7, "lh_cartelnet": 4, "cox": 1}
        if len(sys.argv) > 3:
            trials |= json.loads(sys.argv[3])
        tune(keys, trials)
    elif stage == "final":
        final(keys)
