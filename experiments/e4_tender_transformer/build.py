"""E4 feature build: lot-level labels, per-bid tokens with leak-free bidder history, pairwise bias features.

Usage: python build.py <data_dir> <out_dir>
  data_dir holds bids.parquet, lot_screens.parquet, identity_pairs.parquet, amcu_decisions_v35.parquet

Temporal discipline
  * every history feature of a bid in a lot dated d uses only bids/lots dated strictly before d (calendar day);
  * identity links count only with first_date <= d;
  * no sanction information enters any feature (neither past nor future); AMCU decisions are used only for the label:
    y = 1 if >= 2 of the lot's bidders are named in the SAME decision (dec_id) dated in (d, d + 3y].
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


c = duckdb.connect()
c.execute("set threads=8; set preserve_insertion_order=false")
c.execute(f"set temp_directory='{OUT / 'duck_tmp'}'")
B, S, I, D = (str(DATA / f) for f in ("bids.parquet", "lot_screens.parquet", "identity_pairs.parquet",
                                       "amcu_decisions_v35.parquet"))

# ---------- all bids (history uses every lot, incl. single-bidder lots and pre-2018 data) ----------
c.execute(f"""
create table b as select tender_hash_id || '|' || lot_id as lot, edrpou, cast(event_date as date) as d,
  buyer_edrpou as buyer, won, disqualified as dq, amount, scale, firm_region, buyer_region, n_docs, method, cpv2,
  lot_value, n_bidders, n_priced, price_rank, rel_to_min, rel_to_estimate
from '{B}' where edrpou is not null and event_date is not null""")
log(f"bids {c.execute('select count(*) from b').fetchone()}")

# lots in scope: >= 2 distinct bidders, 2018 .. 2026
c.execute("""create table lots as select lot, min(d) d, any_value(buyer) buyer, any_value(method) as proc,
  any_value(cpv2) cpv2, any_value(buyer_region) region, any_value(lot_value) lot_value, count(distinct edrpou) nb
from b group by lot having count(distinct edrpou) >= 2 and min(d) >= date '2018-01-01'""")
log(f"lots in scope {c.execute('select count(*) from lots').fetchone()}")

# ---------- label ----------
c.execute(f"""create table dec as select edrpou, cast(decision_date as date) dd, dec_id, annulled
from '{D}' where length(edrpou) in (8, 10)""")
c.execute("""create table lab as
with hit as (
  select l.lot, x.dec_id, bool_and(x.annulled) ann, count(distinct b.edrpou) k
  from lots l join b on b.lot = l.lot join dec x on x.edrpou = b.edrpou
  where x.dd > l.d and x.dd <= l.d + interval 3 year
  group by 1, 2 having count(distinct b.edrpou) >= 2)
select lot, 1 as y, max(k) n_named, bool_and(ann) all_annulled, min(dec_id) dec_id from hit group by lot""")
log(f"positive lots {c.execute('select count(*) from lab').fetchone()}")

# ---------- firm history (strictly before the lot's day) ----------
c.execute("""create table fday as select edrpou, d, count(*) nb, sum(won) nw, sum(dq) ndq from b group by 1, 2""")
c.execute("""create table fhist as select edrpou, d,
  coalesce(sum(nb) over w, 0) h_bids, coalesce(sum(nw) over w, 0) h_wins, coalesce(sum(ndq) over w, 0) h_dq,
  min(d) over (partition by edrpou order by d) first_d
from fday window w as (partition by edrpou order by d rows between unbounded preceding and 1 preceding)""")
c.execute("""create table fbday as select edrpou, buyer, d, count(*) nb, sum(won) nw from b group by 1, 2, 3""")
c.execute("""create table fbhist as select edrpou, buyer, d,
  coalesce(sum(nb) over w, 0) hb_bids, coalesce(sum(nw) over w, 0) hb_wins
from fbday window w as (partition by edrpou, buyer order by d rows between unbounded preceding and 1 preceding)""")
log("firm history done")

# ---------- pairs (all co-bids in multi-bidder lots, every year, for history) ----------
c.execute("""create table bm as select b.* from b join (select lot from b group by lot having count(*) >= 2) m using (lot)""")
c.execute("""create table pr as select x.lot, x.d, x.edrpou a, y.edrpou bb, x.won wa, y.won wb
from bm x join bm y on x.lot = y.lot and x.edrpou < y.edrpou""")
log(f"pairs {c.execute('select count(*) from pr').fetchone()}")
c.execute("""create table pday as select a, bb, d, count(*) n, sum(wa) nwa, sum(wb) nwb from pr group by 1, 2, 3""")
c.execute("""create table phist as select a, bb, d,
  coalesce(sum(n) over w, 0) h_co, coalesce(sum(nwa) over w, 0) h_wa, coalesce(sum(nwb) over w, 0) h_wb
from pday window w as (partition by a, bb order by d rows between unbounded preceding and 1 preceding)""")
c.execute(f"""create table idp as select least(firm_a, firm_b) a, greatest(firm_a, firm_b) bb, kind, min(cast(first_date as date)) fd
from '{I}' group by 1, 2, 3""")
kinds = [k for (k,) in c.execute("select distinct kind from idp order by 1").fetchall()]
log(f"identity kinds {kinds}")
kind_cols = ", ".join(f"max(case when i.kind = '{k}' and i.fd <= p.d then 1 else 0 end) id_{k}" for k in kinds)
# pairs restricted to in-scope lots, with history + identity
c.execute(f"""create table pairs as
select p.lot, p.a, p.bb, h.h_co, h.h_wa, h.h_wb, {kind_cols}
from pr p join lots l on l.lot = p.lot
join phist h on h.a = p.a and h.bb = p.bb and h.d = p.d
left join idp i on i.a = p.a and i.bb = p.bb
group by all""")
log(f"in-scope pairs {c.execute('select count(*) from pairs').fetchone()}")

# ---------- tokens ----------
c.execute("""create table tok as
select b.lot, b.edrpou, b.won, b.dq, b.amount, b.scale, (b.firm_region = b.buyer_region)::int same_region, b.n_docs,
  b.price_rank, b.n_priced, b.rel_to_min, b.rel_to_estimate,
  f.h_bids, f.h_wins, f.h_dq, date_diff('day', f.first_d, l.d) days_active,
  coalesce(fb.hb_bids, 0) hb_bids, coalesce(fb.hb_wins, 0) hb_wins
from b join lots l on l.lot = b.lot
join fhist f on f.edrpou = b.edrpou and f.d = b.d
left join fbhist fb on fb.edrpou = b.edrpou and fb.buyer = b.buyer and fb.d = b.d""")
log(f"tokens {c.execute('select count(*) from tok').fetchone()}")

lots = c.execute(f"""select l.*, coalesce(y, 0) y, coalesce(n_named, 0) n_named, coalesce(all_annulled, false) all_annulled,
  s.cv, s.spread, s.kurt, s.skew, s.sd_losers, s.any_dq, s.winner_not_cheapest, s.pct_diff, s.rd, s.n as s_n
from lots l left join lab using (lot)
left join (select tender_hash_id || '|' || lot_id lot, * from '{S}') s using (lot)""").df()
tok = c.execute("select * from tok").df()
pairs = c.execute("select * from pairs").df()
log(f"pulled: lots {len(lots)} tok {len(tok)} pairs {len(pairs)}; positives {lots.y.sum()}")

lots.to_parquet(OUT / "lots.parquet")
tok.to_parquet(OUT / "tokens.parquet")
pairs.to_parquet(OUT / "pairs.parquet")
log("done")
