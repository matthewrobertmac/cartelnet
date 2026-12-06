"""Loading the three views of an origin and fitting the preprocessing on training data only."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .common import FEAT

ACTIVITY = ["n_bids", "n_tenders", "n_buyers", "n_cpv2", "n_buyer_regions", "n_wins", "win_rate", "log_won_value",
            "log_mean_lot_value", "years_active", "days_since_last", "share_price_quotation", "share_below_threshold",
            "share_open_above", "scale_code", "is_sole_trader", "max_bidders", "mean_bidders", "share_single_bid",
            "mean_docs"]
PRICE = ["med_rel_to_estimate", "mean_rel_when_losing", "share_close_loser", "share_cheapest", "share_round_1000",
         "mean_lot_cv", "med_lot_cv", "share_low_cv_lots", "mean_lot_spread", "mean_lot_kurt", "mean_lot_skew",
         "med_lot_rd", "share_rd_gt1", "mean_pct_diff", "n_screened_lots"]
OUTCOME = ["dq_rate", "share_wins_not_cheapest", "share_lots_with_dq", "share_lots_winner_not_cheapest",
           "n_partners_3plus", "top_partner_lots", "top_partner_share", "partner_win_asym"]
IDENTITY = ["n_lots_identity_linked", "n_tenders_same_file", "n_shared_email", "n_shared_phone", "n_shared_person",
            "n_shared_address", "n_shared_file", "n_shared_file_same_tender", "n_identity_links"]
GRAPH = ["cobid_degree", "cobid_wdegree", "cobid_clustering", "cobid_pagerank", "cobid_core", "cobid_comp_size",
         "leiden_size", "ident_degree", "ident_comp_size", "nbr_share_close_loser", "nbr_share_low_cv_lots",
         "nbr_dq_rate", "nbr_share_wins_not_cheapest", "nbr_n_identity_links", "nbr_win_rate", "nbr_partner_win_asym"]
FAMILIES = {"Activity / size": ACTIVITY, "Price screens": PRICE, "Award outcomes": OUTCOME,
            "Identity links": IDENTITY, "Graph statistics": GRAPH}
ALL = ACTIVITY + PRICE + OUTCOME + IDENTITY + GRAPH
NO_IDENTITY = [c for c in ALL if c not in IDENTITY and c not in ("ident_degree", "ident_comp_size", "nbr_n_identity_links")]
# token columns that carry identity evidence (zeroed in the no-identity ablation)
SEQ_IDENTITY_TOKENS = [16, 17]

FAMILY_OF = {c: f for f, cols in FAMILIES.items() for c in cols}


@lru_cache(maxsize=16)
def _firm(T: str) -> pd.DataFrame:
    df = pd.read_parquet(FEAT / f"firm_{T}.parquet")
    num = [c for c in ALL if c in df]
    df[num] = df[num].astype("float64")
    return df


def firms(T: str) -> pd.DataFrame:
    """All firms with features at T (graph nodes), labels attached. Population = seed_sanctioned == 0."""
    return _firm(T).copy()


def population(T: str) -> pd.DataFrame:
    df = _firm(T)
    return df[df.seed_sanctioned == 0].reset_index(drop=True)


def panel(origins: list[str]) -> pd.DataFrame:
    return pd.concat([population(T) for T in origins], ignore_index=True)


class Preprocessor:
    """Signed log1p -> median imputation + missing indicators -> standardisation -> clip(+-6).
    Fitted on the training panel only and reused unchanged for validation and test."""

    def fit(self, df: pd.DataFrame, cols: list[str]):
        self.cols = list(cols)
        x = self._log(df[self.cols])
        self.med = x.median()
        self.miss = [c for c in self.cols if df[c].isna().mean() > 0.005]
        z = x.fillna(self.med)
        self.mu, self.sd = z.mean(), z.std().replace(0, 1).fillna(1)
        return self

    @staticmethod
    def _log(x: pd.DataFrame) -> pd.DataFrame:
        return np.sign(x) * np.log1p(x.abs())

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = self._log(df[self.cols])
        z = ((x.fillna(self.med) - self.mu) / self.sd).clip(-6, 6)
        return np.hstack([z.to_numpy(np.float32), df[self.miss].isna().to_numpy(np.float32)])

    @property
    def names(self) -> list[str]:
        return self.cols + [f"missing:{c}" for c in self.miss]


@dataclass
class Origin:
    """Everything a model needs at one origin: all firms are graph nodes; `pop` marks the scored firms."""
    T: str
    frame: pd.DataFrame          # all firms (incl. already-sanctioned), labels attached
    x: np.ndarray                # (n, d_tab) preprocessed tabular features
    seq_x: np.ndarray            # (n, L, d_tok) float16
    seq_c: np.ndarray            # (n, L, 3) int16
    lengths: np.ndarray          # (n,)
    graph: dict                  # edge arrays
    pop: np.ndarray              # bool (n,)
    y: np.ndarray                # float (n,)


def load_origin(T: str, pre: Preprocessor) -> Origin:
    f = firms(T)
    s = np.load(FEAT / f"seq_{T}.npz")
    g = dict(np.load(FEAT / f"graph_{T}.npz"))
    pop = (f.seed_sanctioned == 0).to_numpy()
    return Origin(T, f, pre.transform(f), s["X"], s["C"], s["lengths"].astype(np.int64), g, pop,
                  f.y.to_numpy(np.float32))
