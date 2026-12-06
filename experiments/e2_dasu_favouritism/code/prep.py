"""Shared feature preparation for E2 (baselines and GNN use the same tender feature matrix)."""
import numpy as np
import pandas as pd

CAT = ["method", "cpv2", "region"]
TENDER_OWN = ["n_lots", "log_val", "max_nb", "mean_nb", "share_single", "n_dq", "has_win", "winner_not_cheapest",
              "cheaper_dq", "win_rte", "win_rtm", "sd_rte", "n_sup"]
BUYER = ["b_c_t", "b_c_t_w", "b_single_rate", "b_nch_rate", "b_repeat_share", "b_top_share", "b_hhi", "b_n_winners_w", "b_win_w"]
BUYER_DASU = ["b_c_mon", "b_c_viol", "b_c_conc", "b_viol_rate", "b_mon_rate", "b_c_mon_w", "b_c_viol_w"]
SUPPLIER = ["w_c_b", "w_c_w", "w_win_rate", "w_win_rate_w", "w_c_b_w", "w_c_w_w", "w_c_buy_w", "w_cl_rate", "w_c_dq",
            "bm_c_b", "bm_win_rate"]
SUPPLIER_DASU = ["w_c_mon", "w_c_viol", "w_viol_per_win", "bm_c_viol", "bm_c_mon"]
PAIR = ["win_prior_wins_from_buyer", "win_wins_from_buyer_w", "win_share_of_buyer_w", "win_new_to_buyer"]
GROUPS = {"tender": TENDER_OWN, "buyer_history": BUYER, "buyer_dasu_history": BUYER_DASU, "supplier_history": SUPPLIER,
          "supplier_dasu_history": SUPPLIER_DASU, "buyer_supplier_pair": PAIR}
NUM = [c for g in GROUPS.values() for c in g]
LOGC = {"n_lots", "max_nb", "mean_nb", "n_dq", "n_sup", "b_c_t", "b_c_t_w", "b_n_winners_w", "b_win_w", "b_c_mon", "b_c_viol",
        "b_c_conc", "b_c_mon_w", "b_c_viol_w", "w_c_b", "w_c_w", "w_c_b_w", "w_c_w_w", "w_c_buy_w", "w_c_dq", "bm_c_b",
        "w_c_mon", "w_c_viol", "bm_c_viol", "bm_c_mon", "win_prior_wins_from_buyer", "win_wins_from_buyer_w"}
SPLITS = {"train": (12, 24), "val": (24, 28), "test": (28, 36)}  # quarter index: 2019Q1..2021Q4, 2022, 2023..2024


def load(feat):
    X = pd.read_parquet(f"{feat}/tenders.parquet")
    X["win_rtm"] = X.win_rtm.clip(upper=3.0)
    for c in ["winner_not_cheapest", "cheaper_dq"]:
        X[c] = X[c].fillna(0)
    pop = X.competitive & (X.monitored_before == 0)
    X["split"] = ""
    for k, (a, b) in SPLITS.items():
        X.loc[pop & (X.qq >= a) & (X.qq < b), "split"] = k
    return X


def numeric_matrix(X, train_mask):
    """log1p for counts, fill missing with 0 (+ missing flags for winner fields), standardise on train rows."""
    M = X[NUM].astype("float64").copy()
    for c in LOGC:
        M[c] = np.log1p(M[c].clip(lower=0))
    M["miss_win_rte"] = X.win_rte.isna().astype(float)
    M["miss_sd_rte"] = X.sd_rte.isna().astype(float)
    M = M.fillna(0.0)
    mu, sd = M[train_mask].mean(), M[train_mask].std().replace(0, 1)
    return ((M - mu) / sd).astype("float32"), list(M.columns)


def onehot(X, train_mask, min_count=200):
    cols = []
    for c in CAT:
        vc = X.loc[train_mask, c].value_counts()
        keep = vc[vc >= min_count].index
        v = X[c].where(X[c].isin(keep), "other")
        cols.append(pd.get_dummies(v, prefix=c, dtype="float32"))
    D = pd.concat(cols, axis=1)
    return D, list(D.columns)
