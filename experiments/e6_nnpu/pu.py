"""
E6 - positive-unlabelled training of the capstone MLP and CartelNet.

Losses (on logits z, logistic surrogate l(z, +1) = softplus(-z), l(z, -1) = softplus(z)):

  censoring PU setting: every firm in the population is a draw from the marginal p(x) (= the
  "unlabelled" sample U, labelled positives included); labelled positives are a draw from p(x | y=1)
  under SCAR. With class prior pi = P(y=1) = base_rate / c (c = label frequency P(s=1 | y=1)):

    R_p+ = E_P softplus(-z)        R_p- = E_P softplus(z)         R_u- = E_U softplus(z)
    uPU  (du Plessis et al. 2015):  pi R_p+ + (R_u- - pi R_p-)
    nnPU (Kiryo et al. 2017):       pi R_p+ + max(0, R_u- - pi R_p-); when the negative-class risk
                                    goes below -beta, the step does gradient ascent on it (-gamma * risk)
  (beta = 0, gamma = 1 as in the paper). At c = 1, uPU is exactly unweighted BCE in expectation.

The capstone engine (`capstone.dl.fit`) is reused unchanged: its `loss_fn` is wrapped so that a config
loss of the form "nnpu:<pi>" / "upu:<pi>" is routed here, every other value to the capstone loss.

Usage:
  python pu.py dev   --arch cartelnet --variants bce nnpu:0.5 ... --seeds 3
  python pu.py final --arch cartelnet --variants ...  (fixed-epoch refit on 2018-2022, from dev results)
Writes scores (population order, no identifiers) to scores/<split>__<arch>__<variant>__s<k>.npy.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capstone import dl, models  # noqa: E402
from capstone.common import FINAL, SEED, TEST, TRAIN, VAL, log  # noqa: E402
from capstone.data import ALL, Preprocessor, load_origin, panel  # noqa: E402
from capstone.dl import DEV, Prepared, fit, predict  # noqa: E402
from capstone.metrics import ap  # noqa: E402

SCO, LOG = HERE / "scores", HERE / "logs"
SCO.mkdir(exist_ok=True)
LOG.mkdir(exist_ok=True)
MAX_EPOCHS, PATIENCE = 25, 4          # capstone final.py protocol
BETA, GAMMA = 0.0, 1.0
NN_ACTIVE = {"steps": 0, "active": 0}  # how often the non-negative correction fires


def pu_loss(kind: str, logit: torch.Tensor, y: torch.Tensor, pi: float, w: float = 1.0) -> torch.Tensor:
    """w > 1 up-weights the positive risk (the cost-sensitive analogue of the capstone's bce_pw)."""
    pos = y > 0.5
    n_p = pos.sum()
    sp_neg = F.softplus(logit)                         # loss of calling a sample negative
    r_u_neg = sp_neg.mean()                            # U = the whole batch (marginal sample)
    if n_p > 0:
        r_p_pos = F.softplus(-logit[pos]).mean()
        r_p_neg = sp_neg[pos].mean()
    else:
        r_p_pos = r_p_neg = logit.new_zeros(())
    neg_risk = r_u_neg - pi * r_p_neg
    if kind == "upu":
        return w * pi * r_p_pos + neg_risk
    NN_ACTIVE["steps"] += 1
    if neg_risk.item() < -BETA:
        NN_ACTIVE["active"] += 1
        return -GAMMA * neg_risk                       # defeat overfitting: push the negative risk back up
    return w * pi * r_p_pos + neg_risk


_capstone_loss = models.loss_fn


def loss_router(kind, logit, y, pos_weight):
    if kind.startswith(("nnpu:", "upu:", "nnpuw:", "upuw:")):
        k, pi = kind.split(":")
        w = pos_weight if k.endswith("w") else 1.0     # pos_weight = sqrt(n_neg / n_pos), as in bce_pw
        return pu_loss(k.rstrip("w"), logit, y, float(pi), w)
    return _capstone_loss(kind, logit, y, pos_weight)


dl.loss_fn = loss_router                               # fit() looks the name up in capstone.dl at call time


def tuned_cfg(arch: str) -> dict:
    f = HERE / "configs" / f"{arch}.json"
    if f.exists():
        return json.loads(f.read_text())["best_cfg"]
    from capstone.tune import DEFAULT
    log(f"WARNING: no tuned config for {arch}, using DEFAULT")
    return dict(DEFAULT) | ({"batch_size": 2048} if arch == "cartelnet" else {})


def variant_cfg(cfg: dict, variant: str, base: float) -> tuple[dict, float | None]:
    """variant = 'bce' (the tuned capstone loss), 'bce_plain', 'nnpu:<c>', 'upu:<c>', or the positive-weighted
    'nnpuw:<c>' / 'upuw:<c>'."""
    if variant == "bce":
        return dict(cfg), None
    if variant == "bce_plain":
        return dict(cfg) | {"loss": "bce"}, None
    k, c = variant.split(":")
    pi = base / float(c)
    return dict(cfg) | {"loss": f"{k}:{pi:.6f}"}, pi


def base_rate(ps: list[Prepared]) -> float:
    return sum(float(p.o.y[p.pop_idx].sum()) for p in ps) / sum(len(p.pop_idx) for p in ps)


def save(split, arch, variant, s, score):
    np.save(SCO / f"{split}__{arch}__{variant.replace(':', '_c')}__s{s}.npy", np.asarray(score, np.float32))


def run_dev(arch: str, variants: list[str], seeds: int) -> None:
    cfg0 = tuned_cfg(arch)
    pre = Preprocessor().fit(panel(TRAIN), ALL)
    tr = [Prepared(load_origin(T, pre), arch, True, DEV) for T in TRAIN]
    va = Prepared(load_origin(VAL, pre), arch, True, DEV)
    te = Prepared(load_origin(TEST, pre), arch, True, DEV)
    base = base_rate(tr)
    yv = va.o.y[va.pop_idx]
    log(f"{arch} dev on {DEV}: train base rate {base:.5f}; cfg {json.dumps(cfg0)}")
    for v in variants:
        out = LOG / f"dev__{arch}__{v.replace(':', '_c')}.json"
        if out.exists():
            log(f"  skip {v} (done)")
            continue
        cfg, pi = variant_cfg(cfg0, v, base)
        recs = []
        for s in range(seeds):
            NN_ACTIVE.update(steps=0, active=0)
            t0 = time.time()
            model, hist, ep = fit(arch, cfg, tr, va, SEED + 100 + s, MAX_EPOCHS, PATIENCE, verbose=False)
            lv = predict(model, va, DEV)
            save("val", arch, v, s, lv)
            save("testdev", arch, v, s, predict(model, te, DEV))
            recs.append({"seed": s, "val_ap": ap(yv, lv), "best_epoch": ep, "epochs_run": len(hist),
                         "minutes": round((time.time() - t0) / 60, 2), "history": hist,
                         "nn_correction_share": NN_ACTIVE["active"] / max(1, NN_ACTIVE["steps"]),
                         "mean_sigmoid_val": float(np.mean(1 / (1 + np.exp(-lv))))})
            log(f"  {arch} {v:10s} seed {s}: val AP {recs[-1]['val_ap']:.4f} ep {ep}/{len(hist)} "
                f"({recs[-1]['minutes']} min, nn-active {recs[-1]['nn_correction_share']:.2f})")
        out.write_text(json.dumps({"arch": arch, "variant": v, "pi": pi, "train_base_rate": base, "cfg": cfg,
                                   "seeds": recs}, indent=1))


def run_final(arch: str, variants: list[str], seeds: int) -> None:
    cfg0 = tuned_cfg(arch)
    pre = Preprocessor().fit(panel(FINAL), ALL)
    fi = [Prepared(load_origin(T, pre), arch, True, DEV) for T in FINAL]
    te = Prepared(load_origin(TEST, pre), arch, True, DEV)
    base = base_rate(fi)
    log(f"{arch} final refit on {DEV}: final-panel base rate {base:.5f}")
    for v in variants:
        out = LOG / f"final__{arch}__{v.replace(':', '_c')}.json"
        if out.exists():
            continue
        dev = json.loads((LOG / f"dev__{arch}__{v.replace(':', '_c')}.json").read_text())
        n_ep = int(np.median([r["best_epoch"] for r in dev["seeds"]]))
        cfg, pi = variant_cfg(cfg0, v, base)
        t0 = time.time()
        for s in range(seeds):
            model, _, _ = fit(arch, cfg, fi, None, SEED + 200 + s, MAX_EPOCHS, fixed_epochs=n_ep, verbose=False)
            save("test", arch, v, s, predict(model, te, DEV))
            log(f"  {arch} {v} final seed {s} done ({n_ep} epochs)")
        out.write_text(json.dumps({"arch": arch, "variant": v, "pi": pi, "final_base_rate": base, "epochs": n_ep,
                                   "seeds": seeds, "minutes": round((time.time() - t0) / 60, 2)}, indent=1))


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("stage", choices=["dev", "final"])
    ap_.add_argument("--arch", required=True)
    ap_.add_argument("--variants", nargs="+", required=True)
    ap_.add_argument("--seeds", type=int, default=3)
    a = ap_.parse_args()
    (run_dev if a.stage == "dev" else run_final)(a.arch, a.variants, a.seeds)
    log("STAGE_DONE")
