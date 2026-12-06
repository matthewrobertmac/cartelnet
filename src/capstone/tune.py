"""
Stage `tune`: random-search hyper-parameter tuning of the deep models on the validation origin.

Every trial trains on the TRAIN origins (2018-2020) and early-stops on VALIDATION (2022) PR-AUC.
Trial 0 of each architecture is a hand-picked default; the remaining trials are sampled from SPACE.
The test origin is never loaded here.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .common import LOGS, SEED, TAB, TRAIN, VAL, log, save_part
from .data import ALL, Preprocessor, load_origin, panel
from .dl import DEV, Prepared, fit

DEFAULT = {"hidden": 128, "d_seq": 64, "seq_layers": 2, "heads": 4, "gnn_layers": 2, "conv": "rgcn",
           "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 512, "loss": "bce_pw"}
SPACE = {"hidden": [64, 128, 256], "d_seq": [32, 64, 128], "seq_layers": [1, 2, 3], "heads": [2, 4],
         "gnn_layers": [1, 2, 3], "dropout": [0.1, 0.2, 0.3, 0.4],
         "weight_decay": [1e-5, 1e-4, 1e-3, 1e-2], "batch_size": [256, 512, 1024], "loss": ["bce", "bce_pw", "focal"]}
# which hyper-parameters matter for which architecture (others are fixed at DEFAULT and not reported)
RELEVANT = {"mlp": ["hidden", "dropout", "lr", "weight_decay", "batch_size", "loss"],
            "seq": ["d_seq", "seq_layers", "heads", "dropout", "lr", "weight_decay", "batch_size", "loss"],
            "gnn": ["hidden", "gnn_layers", "dropout", "lr", "weight_decay", "batch_size", "loss"],
            "cartelnet": ["hidden", "d_seq", "seq_layers", "gnn_layers", "heads", "dropout", "lr",
                          "weight_decay", "batch_size", "loss"]}
GRAPH_ARCHS = {"gnn", "cartelnet"}       # full-graph message passing per step -> large batches
TRIALS = {"mlp": 14, "seq": 8, "gnn": 10, "cartelnet": 12}
MAX_EPOCHS, PATIENCE, BUDGET = 25, 4, 1500          # seconds per trial (hard cap)


def sample(arch: str, rng) -> dict:
    cfg = dict(DEFAULT)
    for k in RELEVANT[arch]:
        if k == "lr":
            cfg["lr"] = float(10 ** rng.uniform(np.log10(2e-4), np.log10(3e-3)))
        else:
            v = SPACE[k][rng.integers(len(SPACE[k]))]
            cfg[k] = v.item() if hasattr(v, "item") else v
    if cfg["hidden"] % cfg["heads"] or cfg["d_seq"] % cfg["heads"]:
        cfg["heads"] = 2
    if arch in GRAPH_ARCHS:
        cfg["batch_size"] = int(rng.choice([2048, 4096]))
    return cfg


def prepare(arch: str, origins: list[str], val: str | None, cols=ALL, use_ident=True):
    pre = Preprocessor().fit(panel(origins), cols)
    tr = [Prepared(load_origin(T, pre), arch, use_ident, DEV) for T in origins]
    va = Prepared(load_origin(val, pre), arch, use_ident, DEV) if val else None
    return pre, tr, va


def run(archs: list[str] | None = None) -> None:
    archs = archs or list(TRIALS)
    for arch in archs:
        log(f"tuning {arch} ({TRIALS[arch]} trials) on {DEV}")
        rng = np.random.default_rng(SEED + sum(map(ord, arch)))
        _, tr, va = prepare(arch, TRAIN, VAL)
        rows = []
        for t in range(TRIALS[arch]):
            cfg = (dict(DEFAULT) | ({"batch_size": 2048} if arch in GRAPH_ARCHS else {})) if t == 0 else sample(arch, rng)
            t0 = time.time()
            _, hist, best_ep = fit(arch, cfg, tr, va, SEED + t, MAX_EPOCHS, PATIENCE, verbose=False, time_budget=BUDGET)
            best = max(h["val_ap"] for h in hist)
            row = {"trial": t, **{k: cfg[k] for k in RELEVANT[arch]}, "val_ap": best, "best_epoch": best_ep,
                   "epochs_run": len(hist), "minutes": round((time.time() - t0) / 60, 1)}
            rows.append(row)
            (LOGS / f"hist_{arch}_t{t}.json").write_text(json.dumps({"cfg": cfg, "history": hist}))
            log(f"  {arch} trial {t:2d}: val AP {best:.4f} at epoch {best_ep}/{len(hist)} "
                f"({row['minutes']} min) {json.dumps({k: cfg[k] for k in RELEVANT[arch]})}")
            pd.DataFrame(rows).to_csv(TAB / f"tuning_{arch}.csv", index=False)
        bestrow = max(rows, key=lambda r: r["val_ap"])
        best_cfg = dict(DEFAULT) | {k: bestrow[k] for k in RELEVANT[arch]}
        json.loads(json.dumps(best_cfg))
        save_part("tuning", arch, {"best_cfg": best_cfg, "best_val_ap": bestrow["val_ap"], "best_trial": bestrow["trial"],
                                   "best_epoch": bestrow["best_epoch"], "trials": len(rows)})
        del tr, va
