"""E2 build: tender-level DASU violation labels, leak-free tabular features and a time-sliced heterogeneous graph.

Leak control
* Every history feature for a tender in calendar quarter q is computed from events in quarters < q (strictly before the
  start of the tender's quarter, hence strictly before the tender date).
* DASU history: a monitoring counts only if it was opened before the quarter start; a violation counts only if its
  conclusion was published before the quarter start.
* Buyers and suppliers enter the graph as quarter snapshots (entity, q). A snapshot receives messages only from tenders in
  quarters q-4..q-1 (history edges) and sends messages to the tenders of quarter q. No edge points backward in time, so
  full-graph message passing cannot move information from the future to the past.

Usage: python build.py <data_dir> <out_dir>
"""
import json
import sys
import time

import duckdb
import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
LOOKBACK = 4
COMPETITIVE = ("aboveThreshold", "aboveThresholdUA", "aboveThresholdEU", "aboveThresholdUA.defense",
               "competitiveDialogueUA", "competitiveDialogueEU", "competitiveDialogueUA.stage2",
               "competitiveDialogueEU.stage2", "closeFrameworkAgreementUA", "esco", "simple.defense")
t0 = time.time()
con = duckdb.connect()
con.sql("SET preserve_insertion_order=false")


def log(m):
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


def q(sql):
    return con.sql(sql)


# ---------------------------------------------------------------- raw bids (2016-2024: history from 2016, nodes from 2018)
q(f"""CREATE TABLE b AS SELECT tender_hash_id t, coalesce(lot_id,'') l, edrpou s, amount, price_rank, n_bidders,
      won, disqualified, rel_to_min, rel_to_estimate, method, buyer_edrpou buyer, buyer_region, cpv2, lot_value,
      event_date d, (year(event_date)-2016)*4 + quarter(event_date)-1 AS qq
      FROM '{DATA}/bids.parquet' WHERE event_date >= '2016-01-01' AND event_date < '2025-01-01'""")
log(f"bids {q('select count(*) from b').fetchall()[0][0]:,}")

q("""CREATE TABLE lot AS SELECT t, l, max(n_bidders) nb, max(lot_value) lv, sum(disqualified) ndq, max(won) has_win,
      max(amount) FILTER (won=1) win_amt, min(price_rank) FILTER (won=1) win_rank,
      avg(rel_to_estimate) FILTER (won=1) win_rte, avg(rel_to_min) FILTER (won=1) win_rtm,
      min(amount) FILTER (disqualified=1) min_dq_amt, stddev_samp(rel_to_estimate) sd_rte
      FROM b GROUP BY 1,2""")
q(f"""CREATE TABLE tend AS
   WITH tb AS (SELECT t, min(d) d, any_value(buyer) buyer, mode(method) AS "method", mode(cpv2) cpv2, mode(buyer_region) region,
                      count(DISTINCT s) n_sup FROM b GROUP BY t),
        tl AS (SELECT t, count(*) n_lots, sum(lv) val, max(nb) max_nb, avg(nb) mean_nb, avg((nb=1)::INT) share_single,
                      sum(ndq) n_dq, max(has_win) has_win, max((win_rank>1)::INT) winner_not_cheapest,
                      max((min_dq_amt < win_amt)::INT) cheaper_dq, avg(win_rte) win_rte, avg(win_rtm) win_rtm,
                      avg(sd_rte) sd_rte FROM lot GROUP BY t)
   SELECT tb.*, tl.* EXCLUDE (t), (year(d)-2016)*4 + quarter(d)-1 AS qq, "method" IN {COMPETITIVE} AS competitive
   FROM tb JOIN tl USING (t)""")
log(f"tenders {q('select count(*) from tend').fetchall()[0][0]:,}")

# ---------------------------------------------------------------- DASU monitorings
q(f"""CREATE TABLE mon AS SELECT monitoring_id, tender_id t, try_cast(left(mon_dateCreated,19) AS TIMESTAMP) md,
      try_cast(left(coalesce(conc_datePublished, conc_dateCreated),19) AS TIMESTAMP) cd,
      coalesce(violationOccurred,false) v, violationType vtype, reasons
      FROM '{DATA}/phase3_compact.parquet'""")
q("""CREATE TABLE mon2 AS SELECT m.*, (year(md)-2016)*4+quarter(md)-1 mq, (year(cd)-2016)*4+quarter(cd)-1 cq,
      tend.buyer, tend.d td FROM mon m LEFT JOIN tend ON tend.t=m.t""")
q("""CREATE TABLE lab AS SELECT t, max((md > td)::INT) monitored_after, max((md <= td)::INT) monitored_before,
      max((md > td AND v)::INT) y, string_agg(CASE WHEN md > td AND v THEN vtype END, '|') vtypes,
      string_agg(CASE WHEN md > td THEN reasons END, '|') reasons
      FROM mon2 WHERE td IS NOT NULL GROUP BY t""")

# ---------------------------------------------------------------- entity-quarter activity and cumulative history
# buyer-quarter activity (tender quarter) + DASU events (monitoring-open quarter, conclusion-publish quarter)
q("""CREATE TABLE bq_act AS
   WITH a AS (SELECT buyer, qq, count(*) n_t, sum(share_single) n_single, sum(winner_not_cheapest) n_nch,
                     sum(cheaper_dq) n_cdq, sum(ln(1+coalesce(val,0))) sum_lv FROM tend GROUP BY 1,2),
        m1 AS (SELECT buyer, mq qq, count(*) n_mon FROM mon2 WHERE buyer IS NOT NULL AND mq IS NOT NULL GROUP BY 1,2),
        m2 AS (SELECT buyer, cq qq, count(*) n_conc, sum(v::INT) n_viol FROM mon2 WHERE buyer IS NOT NULL AND cq IS NOT NULL GROUP BY 1,2)
   SELECT buyer, qq, coalesce(n_t,0) n_t, coalesce(n_single,0) n_single, coalesce(n_nch,0) n_nch, coalesce(n_cdq,0) n_cdq,
          coalesce(sum_lv,0) sum_lv, coalesce(n_mon,0) n_mon, coalesce(n_conc,0) n_conc, coalesce(n_viol,0) n_viol
   FROM a FULL JOIN m1 USING (buyer, qq) FULL JOIN m2 USING (buyer, qq)""")
q("""CREATE TABLE bq_cum AS SELECT buyer, qq,
      sum(n_t) OVER w c_t, sum(n_single) OVER w c_single, sum(n_nch) OVER w c_nch, sum(n_cdq) OVER w c_cdq,
      sum(sum_lv) OVER w c_lv, sum(n_mon) OVER w c_mon, sum(n_conc) OVER w c_conc, sum(n_viol) OVER w c_viol
      FROM bq_act WINDOW w AS (PARTITION BY buyer ORDER BY qq ROWS UNBOUNDED PRECEDING)""")

q("""CREATE TABLE ts AS SELECT t, s, any_value(qq) qq, count(*) n_lots, avg(coalesce(rel_to_min,0)) rtm,
      min(price_rank) rank, max(won) won, max(disqualified) dq, avg(rel_to_estimate) rte, max(n_bidders) nb,
      any_value(buyer) buyer FROM b GROUP BY t, s""")
log(f"tender-supplier edges {q('select count(*) from ts').fetchall()[0][0]:,}")
q("""CREATE TABLE won_mon AS SELECT ts.s, m.mq, m.cq, m.v FROM ts JOIN mon2 m ON m.t=ts.t WHERE ts.won=1""")
q("""CREATE TABLE sq_act AS
   WITH a AS (SELECT s, qq, count(*) n_b, sum(won) n_w, sum(dq) n_dq, sum((rank=1 AND won=0)::INT) n_cheap_lost,
                     count(DISTINCT buyer) n_buy FROM ts GROUP BY 1,2),
        m1 AS (SELECT s, mq qq, count(*) n_mon FROM won_mon WHERE mq IS NOT NULL GROUP BY 1,2),
        m2 AS (SELECT s, cq qq, sum(v::INT) n_viol FROM won_mon WHERE cq IS NOT NULL GROUP BY 1,2)
   SELECT s, qq, coalesce(n_b,0) n_b, coalesce(n_w,0) n_w, coalesce(n_dq,0) n_dq, coalesce(n_cheap_lost,0) n_cl,
          coalesce(n_buy,0) n_buy, coalesce(n_mon,0) n_mon, coalesce(n_viol,0) n_viol
   FROM a FULL JOIN m1 USING (s, qq) FULL JOIN m2 USING (s, qq)""")
q("""CREATE TABLE sq_cum AS SELECT s, qq, sum(n_b) OVER w c_b, sum(n_w) OVER w c_w, sum(n_dq) OVER w c_dq,
      sum(n_cl) OVER w c_cl, sum(n_buy) OVER w c_buy, sum(n_mon) OVER w c_mon, sum(n_viol) OVER w c_viol
      FROM sq_act WINDOW w AS (PARTITION BY s ORDER BY qq ROWS UNBOUNDED PRECEDING)""")
log("entity activity done")

# ---------------------------------------------------------------- snapshot nodes (entity, q) for tenders 2018-2024
QMIN = 8  # 2018Q1
q(f"CREATE TABLE tn AS SELECT row_number() OVER (ORDER BY d, t) - 1 AS tid, * FROM tend WHERE qq >= {QMIN}")
q("CREATE TABLE bqn AS SELECT row_number() OVER () - 1 AS bqid, buyer, qq FROM (SELECT DISTINCT buyer, qq FROM tn)")
q(f"CREATE TABLE sqn AS SELECT row_number() OVER () - 1 AS sqid, s, qq FROM (SELECT DISTINCT s, qq FROM ts WHERE qq >= {QMIN})")
log(f"nodes: tender {q('select count(*) from tn').fetchall()[0][0]:,} buyer-q {q('select count(*) from bqn').fetchall()[0][0]:,} "
    f"supplier-q {q('select count(*) from sqn').fetchall()[0][0]:,}")

# as-of history at snapshot start: cum over quarters < qq, and over quarters < qq-LOOKBACK (window = difference)
BQC = ["c_t", "c_single", "c_nch", "c_cdq", "c_lv", "c_mon", "c_conc", "c_viol"]
SQC = ["c_b", "c_w", "c_dq", "c_cl", "c_buy", "c_mon", "c_viol"]


def asof(node, key, cum, cols, lag, tag):
    sel = ", ".join(f"coalesce(c.{c},0) AS {c}{tag}" for c in cols)
    return q(f"""SELECT n.{key}id_ AS id, {sel} FROM (SELECT *, {node[1]} AS {key}id_, qq - {lag} AS qref FROM {node[0]}) n
                 ASOF LEFT JOIN {cum} c ON c.{key} = n.{key} AND n.qref > c.qq""").df().sort_values("id")


bq_all = asof(("bqn", "bqid"), "buyer", "bq_cum", BQC, 0, "")
bq_old = asof(("bqn", "bqid"), "buyer", "bq_cum", BQC, LOOKBACK, "_old")
sq_all = asof(("sqn", "sqid"), "s", "sq_cum", SQC, 0, "")
sq_old = asof(("sqn", "sqid"), "s", "sq_cum", SQC, LOOKBACK, "_old")
log("as-of history done")

# buyer concentration in the look-back window (wins per supplier for this buyer in quarters qq-4..qq-1)
q(f"""CREATE TABLE pw AS SELECT buyer, s, qq, sum(won) w FROM ts WHERE won=1 GROUP BY 1,2,3""")
q(f"""CREATE TABLE bq_pair AS SELECT n.bqid, n.buyer, n.qq, p.s, sum(p.w) w FROM bqn n JOIN pw p
      ON p.buyer=n.buyer AND p.qq < n.qq AND p.qq >= n.qq - {LOOKBACK} GROUP BY 1,2,3,4""")
bq_conc = q("""SELECT bqid id, sum(w) win_w, sum(w) FILTER (w>=2) / sum(w) repeat_share, max(w)/sum(w) top_share,
               sum(w*w)/(sum(w)*sum(w)) hhi, count(*) n_winners_w FROM bq_pair GROUP BY 1""").df()
log("buyer concentration done")


def build_entity(all_, old, cols, extra=None):
    df = all_.merge(old, on="id")
    for c in cols:
        df[c + "_w"] = df[c] - df[c + "_old"]
    df = df.drop(columns=[c + "_old" for c in cols])
    if extra is not None:
        df = df.merge(extra, on="id", how="left")
    return df.fillna(0)


bq = build_entity(bq_all, bq_old, BQC, bq_conc)
bq["viol_rate"] = bq.c_viol / np.maximum(bq.c_conc, 1)
bq["mon_rate"] = bq.c_mon / np.maximum(bq.c_t, 1)
bq["single_rate"] = bq.c_single / np.maximum(bq.c_t, 1)
bq["nch_rate"] = bq.c_nch / np.maximum(bq.c_t, 1)
sq = build_entity(sq_all, sq_old, SQC)
sq["win_rate"] = sq.c_w / np.maximum(sq.c_b, 1)
sq["win_rate_w"] = sq.c_w_w / np.maximum(sq.c_b_w, 1)
sq["viol_per_win"] = sq.c_viol / np.maximum(sq.c_w, 1)
sq["cl_rate"] = sq.c_cl / np.maximum(sq.c_b, 1)

# ---------------------------------------------------------------- tender-level tabular features
tn = q("""SELECT tn.tid, tn.t, tn.d, tn.qq, tn."method", tn.cpv2, tn.region, tn.competitive, tn.n_lots, ln(1+coalesce(tn.val,0)) log_val,
          tn.max_nb, tn.mean_nb, tn.share_single, tn.n_dq, tn.has_win, tn.winner_not_cheapest, tn.cheaper_dq,
          tn.win_rte, tn.win_rtm, tn.sd_rte, tn.n_sup, bqn.bqid,
          coalesce(lab.y,0) y, coalesce(lab.monitored_after,0) monitored, coalesce(lab.monitored_before,0) monitored_before,
          lab.vtypes, lab.reasons
          FROM tn JOIN bqn USING (buyer, qq) LEFT JOIN lab USING (t) ORDER BY tn.tid""").df()
# pseudonymous buyer cluster id for the bootstrap (dense integer, no identifier leaves duckdb)
tn["buyer_cl"] = q("SELECT dense_rank() OVER (ORDER BY buyer) FROM tn ORDER BY tid").df().iloc[:, 0].values

# winner-buyer favouritism: winner's prior wins from this buyer (window and cumulative) and their share of buyer's wins
q(f"""CREATE TABLE pw_cum AS SELECT buyer, s, qq, sum(w) OVER (PARTITION BY buyer, s ORDER BY qq ROWS UNBOUNDED PRECEDING) cw FROM pw""")
fav = q(f"""WITH wn AS (SELECT tn.tid, tn.buyer, tn.qq, ts.s FROM tn JOIN ts USING (t) WHERE ts.won=1),
             a AS (SELECT wn.tid, wn.qq, coalesce(c.cw,0) cw FROM wn ASOF LEFT JOIN pw_cum c ON c.buyer=wn.buyer AND c.s=wn.s AND wn.qq > c.qq),
             bw AS (SELECT wn.tid, coalesce(bp.w,0) ww FROM wn LEFT JOIN bq_pair bp ON bp.buyer=wn.buyer AND bp.qq=wn.qq AND bp.s=wn.s)
             SELECT a.tid, max(a.cw) win_prior_wins_from_buyer, max(bw.ww) win_wins_from_buyer_w
             FROM a JOIN bw USING (tid) GROUP BY a.tid""").df()
# winner / bidder history (aggregated supplier snapshot features)
q("CREATE TABLE ts2 AS SELECT ts.*, tn.tid, sqn.sqid FROM ts JOIN tn ON tn.t=ts.t JOIN sqn ON sqn.s=ts.s AND sqn.qq=ts.qq")
e_bid = q("SELECT tid, sqid, rtm, rank, won, dq, rte, nb, n_lots FROM ts2").df()
log(f"bid edges (2018+) {len(e_bid):,}")

SQF = ["c_b", "c_w", "win_rate", "win_rate_w", "c_b_w", "c_w_w", "c_buy_w", "c_mon", "c_viol", "viol_per_win", "cl_rate", "c_dq"]
sqf = sq.set_index("id")[SQF]
eb = e_bid[["tid", "sqid", "won"]].join(sqf, on="sqid")
win_agg = eb[eb.won == 1].groupby("tid")[SQF].max().add_prefix("w_")
bid_agg = eb.groupby("tid")[["c_b", "win_rate", "c_viol", "c_mon"]].mean().add_prefix("bm_")
BQF = ["c_t", "c_t_w", "c_mon", "c_viol", "c_conc", "viol_rate", "mon_rate", "c_mon_w", "c_viol_w", "single_rate",
       "nch_rate", "repeat_share", "top_share", "hhi", "n_winners_w", "win_w"]
X = tn.join(bq.set_index("id")[BQF].add_prefix("b_"), on="bqid").join(win_agg, on="tid").join(bid_agg, on="tid")
X = X.merge(fav, on="tid", how="left")
X["win_share_of_buyer_w"] = X.win_wins_from_buyer_w / np.maximum(X.b_win_w, 1)
X["win_new_to_buyer"] = (X.win_prior_wins_from_buyer.fillna(0) == 0).astype(float) * X.has_win
log("tabular features done")

# ---------------------------------------------------------------- graph edges
hist_b = q(f"""SELECT tn.tid, n.bqid FROM tn JOIN bqn n ON n.buyer = tn.buyer AND n.qq > tn.qq AND n.qq <= tn.qq + {LOOKBACK}""").df()
hist_s = q(f"""SELECT ts2.tid, n.sqid, ts2.rtm, ts2.rank, ts2.won, ts2.dq, ts2.rte, ts2.nb, ts2.n_lots FROM ts2 JOIN sqn n
               ON n.s = ts2.s AND n.qq > ts2.qq AND n.qq <= ts2.qq + {LOOKBACK}""").df()
won_from = q("""SELECT sqn.sqid, bp.bqid, bp.w FROM bq_pair bp JOIN sqn ON sqn.s = bp.s AND sqn.qq = bp.qq""").df()
log(f"edges hist_b {len(hist_b):,} hist_s {len(hist_s):,} won_from {len(won_from):,}")

# ---------------------------------------------------------------- save
import os
os.makedirs(OUT, exist_ok=True)
X.drop(columns=["t"]).to_parquet(f"{OUT}/tenders.parquet")
bq.drop(columns=[]).to_parquet(f"{OUT}/bq_nodes.parquet")
sq.to_parquet(f"{OUT}/sq_nodes.parquet")
e_bid.to_parquet(f"{OUT}/e_bid.parquet")
hist_b.to_parquet(f"{OUT}/e_hist_b.parquet")
hist_s.to_parquet(f"{OUT}/e_hist_s.parquet")
won_from.to_parquet(f"{OUT}/e_won_from.parquet")
# violation-type table for analysis (monitorings opened after tender date, violation found), keyed by tid only
vt = q("""SELECT tn.tid, m.vtype, m.reasons FROM mon2 m JOIN tn ON tn.t=m.t WHERE m.md > m.td AND m.v""").df()
vt.to_parquet(f"{OUT}/viol_types.parquet")
pop = X[(X.competitive) & (X.qq >= 12) & (X.qq < 36) & (X.monitored_before == 0)]
stats = {"n_tender_nodes": int(len(X)), "n_bq": int(len(bq)), "n_sq": int(len(sq)), "n_bid_edges": int(len(e_bid)),
         "n_hist_b": int(len(hist_b)), "n_hist_s": int(len(hist_s)), "n_won_from": int(len(won_from)),
         "population": int(len(pop)), "positives": int(pop.y.sum()),
         "excluded_monitored_before": int(((X.competitive) & (X.qq >= 12) & (X.qq < 36) & (X.monitored_before == 1)).sum()),
         "by_year": pop.groupby(pop.d.dt.year).agg(n=("y", "size"), pos=("y", "sum"), mon=("monitored", "sum")).reset_index().astype(int).to_dict("records"),
         "seconds": round(time.time() - t0)}
json.dump(stats, open(f"{OUT}/build_stats.json", "w"), indent=1)
log(json.dumps(stats))
