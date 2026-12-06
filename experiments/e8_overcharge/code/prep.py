"""E8 step 0: one row per awarded lot in a competitive procedure, with the winning price ratio and covariates.

Output (identifiers kept only for joining; never written to the experiment outputs):
  <out>/lots_e8.parquet
"""
import sys
import time

import duckdb

ROOT = "/Users/taras/DeepLearning/cartel-capstone"
out = sys.argv[1]
c = duckdb.connect()
c.execute("SET memory_limit='6GB'; SET threads=4;")
c.execute(f"SET temp_directory='{out}/duck_tmp'")
t = time.time()
c.execute(f"""
CREATE TABLE w AS
SELECT tender_hash_id, lot_id,
       any_value(edrpou) AS winner, any_value(amount) AS win_amount, count(*) AS n_won,
       any_value(method) AS method, any_value(buyer_edrpou) AS buyer, any_value(buyer_region) AS buyer_region,
       any_value(cpv2) AS cpv2, any_value(lot_value) AS lot_value, any_value(event_date) AS event_date,
       any_value(n_bidders) AS n_bidders, any_value(n_priced) AS n_priced, any_value(price_rank) AS win_rank,
       any_value(rel_to_min) AS win_rel_to_min
FROM read_parquet('{ROOT}/data/interim/bids.parquet')
WHERE won = 1
GROUP BY tender_hash_id, lot_id
""")
print("winners", c.execute("select count(*), sum((n_won=1)::int) from w").fetchone(), time.time() - t, flush=True)
c.execute(f"""
CREATE TABLE l AS
SELECT tender_hash_id, lot_id, cpv, buyer_kind, category, n_lots_in_tender
FROM read_parquet('{ROOT}/data/raw/lots.parquet')
""")
c.execute(f"""
COPY (
  SELECT w.tender_hash_id, w.lot_id, w.winner, w.buyer, w.method, w.buyer_region, w.cpv2,
         substr(l.cpv, 1, 3) AS cpv3, substr(l.cpv, 1, 4) AS cpv4, substr(l.cpv, 1, 5) AS cpv5,
         COALESCE(l.buyer_kind, 'na') AS buyer_kind, COALESCE(l.category, 'na') AS category,
         COALESCE(l.n_lots_in_tender, 1) AS n_lots_in_tender,
         w.lot_value, w.win_amount, w.event_date, w.n_bidders, w.n_priced, w.win_rank, w.win_rel_to_min,
         ln(w.win_amount / w.lot_value) AS y,
         s.cv AS screen_cv
  FROM w LEFT JOIN l USING (tender_hash_id, lot_id)
  LEFT JOIN read_parquet('{ROOT}/data/interim/lot_screens.parquet') s USING (tender_hash_id, lot_id)
  WHERE w.n_won = 1 AND w.win_amount IS NOT NULL AND w.lot_value > 0
    AND w.win_amount / w.lot_value BETWEEN 0.05 AND 3.0
    AND w.method NOT IN ('esco', 'closeFrameworkAgreementSelectionUA', 'closeFrameworkAgreementUA')
    AND w.method NOT LIKE 'competitiveDialogue%'
    AND w.event_date >= TIMESTAMP '2016-01-01'
) TO '{out}/lots_e8.parquet' (FORMAT parquet)
""")
print(c.execute(f"""select year(event_date) y, count(*), avg(y), avg((n_priced=1)::int) single
                   from '{out}/lots_e8.parquet' group by 1 order by 1""").df().to_string(), time.time() - t)
