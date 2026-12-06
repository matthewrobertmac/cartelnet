"""E3 step 1: chronological stream of pairwise co-bid events (lots with 2-30 bidders), 2016 -> 2024-12-31.

One row per unordered firm pair (a < b in node index) per lot, with features in (a, b) orientation; the
training code flips the asymmetric columns for the b -> a message. Identity-at-t: a pair carries an
identity-link kind only if identity_pairs.first_date <= event time.  Firms are restricted to the union of
firm tables (graph nodes) at the origins 2018-2024. Output is index-coded (no firm identifiers leave the
local machine except in the node map, which stays in data/ and is never written to outputs).
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path("/Users/taras/DeepLearning/cartel-capstone")
OUT = Path(__file__).resolve().parent / "data"
ORIGINS = ["2018-12-31", "2019-12-31", "2020-12-31", "2021-12-31", "2022-12-31", "2024-12-31"]
KINDS = ["file", "file_tender", "person", "phone", "address", "email"]

u = set()
for T in ORIGINS:
    u |= set(pd.read_parquet(ROOT / f"data/features/firm_{T}.parquet", columns=["edrpou"]).edrpou)
nodes = pd.DataFrame({"edrpou": sorted(u)})
nodes["nid"] = np.arange(len(nodes), dtype=np.int64)
nodes.to_parquet(OUT / "nodes.parquet")

con = duckdb.connect()
con.execute("SET threads=8")
con.register("N", nodes)
ident = pd.read_parquet(ROOT / "data/interim/identity_pairs.parquet")
con.register("I", ident)
kind_cols = ",\n".join(
    f"max(CASE WHEN i.kind='{k}' AND i.first_date <= p.t THEN 1 ELSE 0 END)::TINYINT AS id_{k}" for k in KINDS)
q = f"""
WITH b AS (
  SELECT x.tender_hash_id || '|' || x.lot_id AS lot, N.nid, x.edrpou, x.event_date AS t,
         ln(least(greatest(coalesce(x.rel_to_min, 1.0), 1.0), 10.0)) AS lrel,
         x.won, x.disqualified, x.price_rank, x.n_bidders, x.n_priced,
         ln(1 + coalesce(x.lot_value, 0)) AS llv
  FROM read_parquet('{ROOT}/data/interim/bids.parquet') x JOIN N USING (edrpou)
  WHERE x.n_bidders BETWEEN 2 AND 30 AND x.event_date <= TIMESTAMP '2024-12-31 23:59:59'
), p AS (
  SELECT a.lot, a.t, a.nid AS src, b.nid AS dst, a.edrpou AS ea, b.edrpou AS eb,
         a.lrel AS lrel_a, b.lrel AS lrel_b, a.won AS won_a, b.won AS won_b,
         a.disqualified AS dq_a, b.disqualified AS dq_b,
         (coalesce(a.price_rank, 0) - coalesce(b.price_rank, 0)) / a.n_bidders AS rank_gap,
         (a.won = 0 AND b.won = 1 AND a.n_priced >= 2 AND exp(a.lrel) BETWEEN 1.0001 AND 1.03)::INT AS close_a,
         (b.won = 0 AND a.won = 1 AND b.n_priced >= 2 AND exp(b.lrel) BETWEEN 1.0001 AND 1.03)::INT AS close_b,
         ln(a.n_bidders) AS lnb, a.llv
  FROM b a JOIN b b ON a.lot = b.lot AND a.nid < b.nid
)
SELECT epoch(p.t)::DOUBLE AS ts, p.src, p.dst, lrel_a, lrel_b, won_a, won_b, dq_a, dq_b, rank_gap, close_a, close_b,
       lnb, llv, {kind_cols}
FROM p LEFT JOIN I i ON i.firm_a = least(p.ea, p.eb) AND i.firm_b = greatest(p.ea, p.eb)
GROUP BY ALL
ORDER BY ts, p.src, p.dst
"""
df = con.execute(q).df()
print(len(df), df.ts.min(), df.ts.max(), file=sys.stderr)
feat_cols = ["lrel_a", "lrel_b", "won_a", "won_b", "dq_a", "dq_b", "rank_gap", "close_a", "close_b", "lnb", "llv"] + \
            [f"id_{k}" for k in KINDS]
X = df[feat_cols].to_numpy(np.float32)
X[:, feat_cols.index("llv")] = (X[:, feat_cols.index("llv")] - 11.0) / 3.0
np.savez(OUT / "events.npz", ts=df.ts.to_numpy(np.float64), src=df.src.to_numpy(np.int32), dst=df.dst.to_numpy(np.int32),
         x=X.astype(np.float16), cols=np.array(feat_cols))
print("identity share", (X[:, -6:].sum(1) > 0).mean(), "llv mean/sd", X[:, 10].mean(), X[:, 10].std(), file=sys.stderr)
