"""Ground truth: the AMCU bid-rigging register (data.gov.ua), de-duplicated.

Uses the v3.5 de-duplicated register of the research study (decision numbers normalised, 46 body
spellings mapped to 9 offices, date typos resolved). Corrections applied here:
  * 11-digit identifiers (3 rows) are not valid EDRPOU (8 digits) or RNOKPP (10 digits) codes and
    are dropped;
  * a firm's label at origin T is its FIRST decision after T; firms with any decision <= T are
    removed from the population at T (they are already known to the regulator);
  * co-defendant components (union-find over decisions in the label window) are the clusters of
    the bootstrap, so a cartel counts once when resampling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import LAB


def union_find(groups) -> dict:
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for members in groups:
        m = list(members)
        for o in m:
            find(o)
        for o in m[1:]:
            ra, rb = find(o), find(m[0])
            if ra != rb:
                parent[ra] = rb
    return {f: find(f) for f in parent}


def decisions() -> pd.DataFrame:
    d = pd.read_parquet(LAB / "v3.5" / "amcu_decisions_v35.parquet")
    d = d[d.edrpou.str.len().isin([8, 10])].copy()
    d["decision_date"] = pd.to_datetime(d.decision_date)
    return d


def label_frame(edrpou: pd.Series, T: str, E: str, dec: pd.DataFrame | None = None) -> pd.DataFrame:
    """Label columns for the firms in `edrpou` at origin T with label window (T, E]."""
    dec = decisions() if dec is None else dec
    T_, E_ = pd.Timestamp(T), pd.Timestamp(E)
    first_any = dec.groupby("edrpou").decision_date.min()
    first_valid = dec[~dec.annulled].groupby("edrpou").decision_date.min()
    out = pd.DataFrame({"edrpou": edrpou.to_numpy()})
    fd = out.edrpou.map(first_any)
    out["seed_sanctioned"] = (fd <= T_).astype(int)
    out["y"] = ((fd > T_) & (fd <= E_)).astype(int)
    fv = out.edrpou.map(first_valid)
    out["y_excl_annulled"] = ((fv > T_) & (fv <= E_)).astype(int)
    post = dec[(dec.decision_date > T_) & (dec.decision_date <= E_)].sort_values(["decision_date", "dec_id"])
    root = union_find(post.groupby("dec_id").edrpou.apply(lambda s: sorted(set(s))).tolist())
    out["comp"] = out.edrpou.map(root)
    if post.empty:                                   # scoring-only origin: no label window
        out["office"], out["first_post"], out["dec_id"], out["cases_size"] = None, pd.NaT, -1, 0
        return out
    first = post.drop_duplicates("edrpou").set_index("edrpou")
    out["office"] = out.edrpou.map(first.office)
    out["first_post"] = out.edrpou.map(first.decision_date)
    out["dec_id"] = out.edrpou.map(first.dec_id).fillna(-1).astype(int)
    out["cases_size"] = out.dec_id.map(post.groupby("dec_id").edrpou.nunique()).fillna(0).astype(int)
    return out


def clusters(df: pd.DataFrame) -> np.ndarray:
    """Bootstrap cluster per row: the co-defendant component for positives, the firm itself otherwise."""
    return np.where(df.y == 1, "c" + df.comp.astype(str), "f" + df.edrpou.astype(str))
