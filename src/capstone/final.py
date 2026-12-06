"""
Stage `final`: train the selected deep models over several seeds and score validation and test.

For each model (best configuration from `tune`):
  dev   : N_DEV seeds trained on TRAIN with early stopping on VALIDATION -> val scores (seed spread),
          and scores of the locked TEST origin from the dev models (used for calibration analysis only);
  final : N_FINAL seeds refit on the FINAL panel (2018-2022) for a fixed number of epochs (median best
          epoch of the dev seeds), scoring TEST. The seed-ensemble score is the mean logit.

Ablations reuse CartelNet's configuration: no identity evidence anywhere, no graph branch (tab+seq).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from .common import FINAL, LOGS, MOD, SCO, SEED, TEST, TRAIN, VAL, log, read_part, save_part
from .data import ALL, NO_IDENTITY
from .dl import DEV, Prepared, fit, predict
from .data import Preprocessor, load_origin, panel
from .metrics import ap

N_DEV, N_FINAL = 3, 5
MAX_EPOCHS, PATIENCE = 25, 4
NAMES = {"mlp": "D1_mlp", "seq": "D2_bidseq_transformer", "gnn": "D3_firm_gnn", "cartelnet": "D4_cartelnet",
         "cartelnet_noident": "A1_cartelnet_no_identity", "tabseq": "A2_cartelnet_no_graph"}


def spec(key: str, tuning: dict) -> tuple[str, dict, list[str], bool]:
    if key == "cartelnet_noident":
        return "cartelnet", tuning["cartelnet"]["best_cfg"], NO_IDENTITY, False
    if key == "tabseq":
        return "tabseq", tuning["cartelnet"]["best_cfg"], ALL, True
    return key, tuning[key]["best_cfg"], ALL, True


def save(split, name, frame, pop_idx, score):
    pd.DataFrame({"edrpou": frame.edrpou.to_numpy()[pop_idx], "score": np.asarray(score, float)}).to_parquet(
        SCO / f"{split}__{name}.parquet", index=False)


def run(keys: list[str] | None = None) -> None:
    keys = keys or list(NAMES)
    tuning = read_part("tuning")
    for key in keys:
        arch, cfg, cols, use_ident = spec(key, tuning)
        name = NAMES[key]
        t0 = time.time()
        log(f"{name}: arch={arch} ident={use_ident} cfg={json.dumps(cfg)}")

        # ---- development seeds (train -> early stop on val) ----
        pre = Preprocessor().fit(panel(TRAIN), cols)
        tr = [Prepared(load_origin(T, pre), arch, use_ident, DEV) for T in TRAIN]
        va = Prepared(load_origin(VAL, pre), arch, use_ident, DEV)
        te = Prepared(load_origin(TEST, pre), arch, use_ident, DEV)
        val_scores, td_scores, best_eps, hists, val_aps = [], [], [], [], []
        for s in range(N_DEV):
            model, hist, ep = fit(arch, cfg, tr, va, SEED + 100 + s, MAX_EPOCHS, PATIENCE, use_ident=use_ident,
                                  verbose=False)
            v = predict(model, va, DEV)
            val_scores.append(v)
            td_scores.append(predict(model, te, DEV))
            best_eps.append(ep)
            hists.append(hist)
            val_aps.append(ap(va.o.y[va.pop_idx], v))
            log(f"  dev seed {s}: val AP {val_aps[-1]:.4f} (best epoch {ep})")
            if s == 0:
                torch.save(model.state_dict(), MOD / f"{name}_dev.pt")
        for s, v in enumerate(val_scores):
            save(f"val_s{s}", name, va.o.frame, va.pop_idx, v)
        save("val", name, va.o.frame, va.pop_idx, np.mean(val_scores, 0))
        save("testdev", name, te.o.frame, te.pop_idx, np.mean(td_scores, 0))
        (LOGS / f"final_hist_{name}.json").write_text(json.dumps(hists))
        del tr, va, te

        # ---- final refit on train+val origins, fixed epochs ----
        n_ep = int(np.median(best_eps))
        pre_f = Preprocessor().fit(panel(FINAL), cols)
        fi = [Prepared(load_origin(T, pre_f), arch, use_ident, DEV) for T in FINAL]
        te = Prepared(load_origin(TEST, pre_f), arch, use_ident, DEV)
        test_scores = []
        for s in range(N_FINAL):
            model, _, _ = fit(arch, cfg, fi, None, SEED + 200 + s, MAX_EPOCHS, fixed_epochs=n_ep, use_ident=use_ident,
                              verbose=False)
            sc = predict(model, te, DEV)
            test_scores.append(sc)
            save(f"test_s{s}", name, te.o.frame, te.pop_idx, sc)
            if s == 0:
                torch.save({"state": model.state_dict(), "cfg": cfg, "arch": arch, "cols": cols, "use_ident": use_ident},
                           MOD / f"{name}_final.pt")
            log(f"  final seed {s} done ({n_ep} epochs)")
        save("test", name, te.o.frame, te.pop_idx, np.mean(test_scores, 0))
        state = {"arch": arch, "cfg": cfg, "use_ident": use_ident, "n_features": len(cols),
                       "dev_best_epochs": best_eps, "final_epochs": n_ep,
                       "dev_val_ap_per_seed": val_aps,
                       "minutes": round((time.time() - t0) / 60, 1),
                       "params": int(sum(p.numel() for p in model.parameters()))}
        save_part("final", name, state)
        del fi, te
        log(f"{name} done in {state['minutes']} min")
