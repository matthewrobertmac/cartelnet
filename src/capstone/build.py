"""
Stage `build`: raw Prozorro extracts -> clean bid table -> per-origin model inputs.

Three views of every firm at every origin T (all from data dated <= T):
  1. a TABULAR vector  (firm_<T>.parquet): activity, Imhof/Huber price screens, award-outcome screens,
     identity links, hand-crafted graph statistics           -> baselines + MLP
  2. a BID SEQUENCE    (seq_<T>.npz): the firm's last L bids, one token per bid with
     price/outcome/lot-screen/identity features and categorical ids  -> Transformer
  3. a FIRM GRAPH      (graph_<T>.npz): co-bidding edges (>= 2 shared lots in the window) and
     identity edges (shared e-mail/phone/person/address/file), with edge attributes -> GNN

Leakage rule: a bid is dated by its lot's event date (end of the tender period, when bids become
public). Identity links are dated by the later of the two firms' first use of the identifier.

Corrections relative to the research pipeline (see report, Table "What we fixed"):
  * timing screens are dropped: before 2023 `bid_date` is a last-modified time, not the submission
    time (share of bids within 10 min of a rival falls from ~40% to ~7% when the field changes);
  * "seed" features (neighbours already sanctioned) are dropped: they rely on decision dates that
    were often published months later, and they did not help;
  * identifiers that are not 8- or 10-digit codes are dropped.
"""
from __future__ import annotations

import json

import igraph as ig
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .common import (CFG, FEAT, INT, ORIGINS, RAW, duck, label_end, log, manifest, sha256, update_metrics,
                     window_start)
from .labels import decisions, label_frame

BP = CFG["identity"]["boilerplate_max_firms"]
L = CFG["sequence"]["max_len"]
KINDS = ["email", "phone", "person", "address", "file", "file_tender"]


# ───────────────────────────── 1. clean bids, screens, identity ─────────────────────────────
def build_tables(c) -> dict:
    log("lots + bids (dedupe re-submissions, plausibility filter, ranks, outcomes)")
    c.execute(f"""
    CREATE OR REPLACE TABLE lots AS
    SELECT tender_hash_id, lot_id, method, buyer_edrpou, buyer_region, lot_value, substr(cpv, 1, 2) AS cpv2,
           COALESCE(tender_end, auction_start, date_created) AS event_date
    FROM read_parquet('{RAW}/lots.parquet')
    WHERE (currency = 'UAH' OR currency IS NULL)
      AND COALESCE(tender_end, auction_start, date_created) >= TIMESTAMP '{CFG['population']['date_min']}'
      AND COALESCE(tender_end, auction_start, date_created) <  TIMESTAMP '{CFG['population']['date_max_exclusive']}';

    CREATE OR REPLACE TABLE b0 AS
    SELECT * FROM (
      SELECT b.*, row_number() OVER (PARTITION BY b.tender_hash_id, b.lot_id, b.edrpou
                                     ORDER BY b.bid_date DESC NULLS LAST) AS rn
      FROM read_parquet('{RAW}/bids.parquet') b
      WHERE b.edrpou IS NOT NULL AND length(b.edrpou) IN (8, 10) AND regexp_full_match(b.edrpou, '[0-9]+')
        AND COALESCE(b.bid_status, '') NOT IN ('deleted', 'draft')
        AND COALESCE(b.lot_value_status, '') NOT IN ('deleted', 'draft')
    ) WHERE rn = 1;

    CREATE OR REPLACE TABLE aw AS
    SELECT tender_hash_id, lot_id, bid_id,
           max(award_status = 'active')::INT AS won, max(award_status = 'unsuccessful')::INT AS disqualified
    FROM read_parquet('{RAW}/awards.parquet') WHERE bid_id IS NOT NULL GROUP BY ALL;

    CREATE OR REPLACE TABLE bids AS
    WITH j AS (
      SELECT b0.tender_hash_id, b0.lot_id, b0.bid_id, b0.edrpou,
             CASE WHEN b0.amount > 0 AND COALESCE(b0.currency, 'UAH') = 'UAH'
                   AND (l.lot_value IS NULL OR l.lot_value <= 0 OR b0.amount / l.lot_value BETWEEN 0.05 AND 3.0)
                  THEN b0.amount END AS amount,
             b0.scale, b0.firm_region, b0.email_h, b0.phone1_h, b0.phone2_h, b0.person_h, b0.address_h, b0.n_docs,
             l.method, l.buyer_edrpou, l.buyer_region, l.cpv2, l.lot_value, l.event_date,
             COALESCE(aw.won, 0) AS won, COALESCE(aw.disqualified, 0) AS disqualified
      FROM b0 JOIN lots l USING (tender_hash_id, lot_id)
      LEFT JOIN aw USING (tender_hash_id, lot_id, bid_id))
    SELECT *, count(*) OVER w AS n_bidders, count(amount) OVER w AS n_priced,
           CASE WHEN amount IS NOT NULL THEN rank() OVER (PARTITION BY tender_hash_id, lot_id ORDER BY amount ASC NULLS LAST) END AS price_rank,
           amount / NULLIF(min(amount) OVER w, 0) AS rel_to_min,
           amount / NULLIF(lot_value, 0)          AS rel_to_estimate
    FROM j WINDOW w AS (PARTITION BY tender_hash_id, lot_id);
    """)

    log("identity: identifiers shared across firms (boilerplate filter > %d firms)" % BP)
    c.execute(f"""
    CREATE OR REPLACE TABLE ident_long AS
    SELECT tender_hash_id, lot_id, edrpou, event_date, kind, h FROM (
      SELECT tender_hash_id, lot_id, edrpou, event_date, 'email' AS kind, email_h AS h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, event_date, 'phone', phone1_h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, event_date, 'phone', phone2_h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, event_date, 'person', person_h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, event_date, 'address', address_h FROM bids)
    WHERE h IS NOT NULL;

    CREATE OR REPLACE TABLE ident_ok AS
    SELECT kind, h FROM ident_long GROUP BY ALL HAVING count(DISTINCT edrpou) BETWEEN 2 AND {BP};

    CREATE OR REPLACE TABLE ident_firm AS
    SELECT i.edrpou, i.kind, i.h, min(i.event_date) AS first_date
    FROM ident_long i JOIN ident_ok USING (kind, h) GROUP BY ALL;

    -- (lot, firm) pairs where a RIVAL in the same lot shares an identifier with the firm
    CREATE OR REPLACE TABLE lot_firm_ident AS
    WITH x AS (SELECT DISTINCT i.tender_hash_id, i.lot_id, i.edrpou, i.kind, i.h
               FROM ident_long i JOIN ident_ok USING (kind, h)),
    g AS (SELECT tender_hash_id, lot_id, kind, h FROM x GROUP BY ALL HAVING count(DISTINCT edrpou) >= 2)
    SELECT DISTINCT x.tender_hash_id, x.lot_id, x.edrpou FROM x JOIN g USING (tender_hash_id, lot_id, kind, h);

    CREATE OR REPLACE TABLE ident_pairs AS
    SELECT a.edrpou AS firm_a, b.edrpou AS firm_b, a.kind, min(greatest(a.first_date, b.first_date)) AS first_date
    FROM ident_firm a JOIN ident_firm b ON a.kind = b.kind AND a.h = b.h AND a.edrpou < b.edrpou
    GROUP BY ALL;

    -- identical bid files reused by different firms (buyer-published templates removed)
    CREATE OR REPLACE TABLE doc_pairs AS
    WITH d AS (SELECT l.* FROM read_parquet('{RAW}/doc_links.parquet') l
               ANTI JOIN read_parquet('{RAW}/buyer_doc_hashes.parquet') bd USING (file_h)
               WHERE l.n_firms <= {BP} AND length(l.edrpou) IN (8, 10))
    SELECT a.edrpou AS firm_a, b.edrpou AS firm_b, 'file' AS kind, min(greatest(a.first_upload, b.first_upload)) AS first_date
    FROM d a JOIN d b ON a.file_h = b.file_h AND a.edrpou < b.edrpou GROUP BY ALL;

    -- byte-identical files inside the SAME tender (the evidence AMCU itself uses)
    CREATE OR REPLACE TABLE tender_file AS
    SELECT DISTINCT l.tender_hash_id, l.file_h, l.edrpou
    FROM read_parquet('{RAW}/doc_links_same_tender.parquet') l
    ANTI JOIN read_parquet('{RAW}/buyer_doc_hashes.parquet') bd USING (file_h)
    WHERE length(l.edrpou) IN (8, 10);

    CREATE OR REPLACE TABLE doc_tender_pairs AS
    WITH te AS (SELECT tender_hash_id, min(event_date) AS event_date FROM lots GROUP BY 1)
    SELECT a.edrpou AS firm_a, b.edrpou AS firm_b, 'file_tender' AS kind, min(te.event_date) AS first_date
    FROM tender_file a JOIN tender_file b ON a.tender_hash_id = b.tender_hash_id AND a.file_h = b.file_h AND a.edrpou < b.edrpou
    JOIN te ON te.tender_hash_id = a.tender_hash_id GROUP BY ALL;

    CREATE OR REPLACE TABLE tender_firm_file AS
    SELECT DISTINCT a.tender_hash_id, a.edrpou FROM tender_file a JOIN tender_file b
      ON a.tender_hash_id = b.tender_hash_id AND a.file_h = b.file_h AND a.edrpou <> b.edrpou;

    CREATE OR REPLACE TABLE ident_all AS
    SELECT * FROM ident_pairs UNION ALL SELECT * FROM doc_pairs UNION ALL SELECT * FROM doc_tender_pairs;
    """)

    log("lot screens (Imhof 2018; Huber & Imhof 2019) on lots with >= 2 priced bids")
    c.execute("""
    CREATE OR REPLACE TABLE lot_screens AS
    WITH p AS (SELECT * FROM bids WHERE amount IS NOT NULL AND n_priced >= 2),
    agg AS (
      SELECT tender_hash_id, lot_id, any_value(event_date) AS event_date, count(*) AS n,
             stddev_samp(amount) / avg(amount) AS cv, (max(amount) - min(amount)) / min(amount) AS spread,
             kurtosis(amount) AS kurt, skewness(amount) AS skew,
             min(amount) FILTER (WHERE price_rank = 1) AS b1, min(amount) FILTER (WHERE price_rank = 2) AS b2,
             stddev_samp(amount) FILTER (WHERE price_rank >= 2) AS sd_losers,
             max(disqualified) AS any_dq,
             max(CASE WHEN won = 1 AND price_rank > 1 THEN 1 ELSE 0 END) AS winner_not_cheapest
      FROM p GROUP BY 1, 2)
    SELECT *, (b2 - b1) / NULLIF(b1, 0) AS pct_diff, (b2 - b1) / NULLIF(sd_losers, 0) AS rd FROM agg;

    CREATE OR REPLACE TABLE pair_lots AS
    SELECT a.edrpou AS firm_a, b.edrpou AS firm_b, a.event_date, a.won AS a_won, b.won AS b_won,
           abs(ln(a.rel_to_min) - ln(b.rel_to_min)) AS rel_gap
    FROM bids a JOIN bids b ON a.tender_hash_id = b.tender_hash_id AND a.lot_id = b.lot_id AND a.edrpou < b.edrpou
    WHERE a.n_bidders BETWEEN 2 AND 30;
    """)
    sizes = {t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
             for t in ["lots", "bids", "lot_screens", "pair_lots", "ident_pairs", "doc_pairs", "doc_tender_pairs",
                       "lot_firm_ident", "tender_firm_file"]}
    log(f"table sizes {sizes}")
    c.execute(f"COPY bids TO '{INT / 'bids.parquet'}' (FORMAT parquet, COMPRESSION zstd)")
    c.execute(f"COPY lot_screens TO '{INT / 'lot_screens.parquet'}' (FORMAT parquet)")
    c.execute(f"COPY ident_all TO '{INT / 'identity_pairs.parquet'}' (FORMAT parquet)")
    return sizes


# ───────────────────────────── 2. tabular firm features ─────────────────────────────
FIRM_SQL = """
WITH w AS (SELECT * FROM bids WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}'),
ls AS (SELECT * FROM lot_screens WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}'),
base AS (
  SELECT edrpou,
    count(*) AS n_bids, count(DISTINCT tender_hash_id) AS n_tenders, count(DISTINCT buyer_edrpou) AS n_buyers,
    count(DISTINCT cpv2) AS n_cpv2, count(DISTINCT buyer_region) AS n_buyer_regions,
    sum(won) AS n_wins, avg(won) AS win_rate,
    ln(1 + COALESCE(sum(CASE WHEN won = 1 THEN amount END), 0)) AS log_won_value,
    ln(1 + avg(lot_value)) AS log_mean_lot_value,
    date_diff('day', min(event_date), TIMESTAMP '{T}') / 365.25 AS years_active,
    date_diff('day', max(event_date), TIMESTAMP '{T}') AS days_since_last,
    avg((method = 'priceQuotation')::INT) AS share_price_quotation,
    avg((method = 'belowThreshold')::INT) AS share_below_threshold,
    avg((method LIKE 'aboveThreshold%')::INT) AS share_open_above,
    max(CASE WHEN scale = 'sme' THEN 1 WHEN scale = 'mid' THEN 2 WHEN scale = 'large' THEN 3 ELSE 0 END) AS scale_code,
    max((length(edrpou) = 10)::INT) AS is_sole_trader,
    max(n_bidders) AS max_bidders, avg(n_bidders) AS mean_bidders, avg((n_bidders = 1)::INT) AS share_single_bid,
    avg(n_docs) AS mean_docs,
    median(rel_to_estimate) AS med_rel_to_estimate,
    avg(CASE WHEN won = 0 AND n_priced >= 2 THEN rel_to_min END) AS mean_rel_when_losing,
    avg(CASE WHEN won = 0 AND n_priced >= 2 THEN (rel_to_min BETWEEN 1.0001 AND 1.03)::INT END) AS share_close_loser,
    avg(CASE WHEN n_priced >= 2 THEN (price_rank = 1)::INT END) AS share_cheapest,
    avg(CASE WHEN amount IS NOT NULL THEN (amount % 1000 = 0)::INT END) AS share_round_1000,
    avg(disqualified) AS dq_rate,
    avg(CASE WHEN won = 1 THEN (price_rank > 1)::INT END) AS share_wins_not_cheapest
  FROM w GROUP BY edrpou),
scr AS (
  SELECT w.edrpou, avg(ls.cv) AS mean_lot_cv, median(ls.cv) AS med_lot_cv, avg((ls.cv < 0.03)::INT) AS share_low_cv_lots,
    avg(ls.spread) AS mean_lot_spread, avg(ls.kurt) AS mean_lot_kurt, avg(ls.skew) AS mean_lot_skew,
    median(ls.rd) AS med_lot_rd, avg((ls.rd > 1)::INT) AS share_rd_gt1, avg(ls.pct_diff) AS mean_pct_diff,
    avg(ls.any_dq) AS share_lots_with_dq, avg(ls.winner_not_cheapest) AS share_lots_winner_not_cheapest,
    count(*) AS n_screened_lots
  FROM w JOIN ls USING (tender_hash_id, lot_id) GROUP BY w.edrpou),
idl AS (SELECT w.edrpou, count(*) AS n_lots_identity_linked FROM w JOIN lot_firm_ident USING (tender_hash_id, lot_id, edrpou) GROUP BY 1),
tff AS (SELECT w.edrpou, count(DISTINCT w.tender_hash_id) AS n_tenders_same_file FROM w JOIN tender_firm_file USING (tender_hash_id, edrpou) GROUP BY 1),
pairs AS (
  SELECT firm AS edrpou, count(*) AS n_partners_3plus, max(n) AS top_partner_lots,
         max(n * 1.0 / NULLIF(nt, 0)) AS top_partner_share, avg(abs(wa - wb) * 1.0 / n) AS partner_win_asym
  FROM (SELECT firm_a AS firm, count(*) AS n, sum(a_won) AS wa, sum(b_won) AS wb FROM pair_lots
          WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}' GROUP BY firm_a, firm_b
        UNION ALL
        SELECT firm_b, count(*), sum(b_won), sum(a_won) FROM pair_lots
          WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}' GROUP BY firm_a, firm_b) p
  JOIN (SELECT edrpou, count(*) AS nt FROM w GROUP BY 1) t ON t.edrpou = p.firm
  WHERE n >= 3 GROUP BY firm),
idp AS (
  SELECT firm AS edrpou,
    count(DISTINCT other) FILTER (WHERE kind = 'email') AS n_shared_email,
    count(DISTINCT other) FILTER (WHERE kind = 'phone') AS n_shared_phone,
    count(DISTINCT other) FILTER (WHERE kind = 'person') AS n_shared_person,
    count(DISTINCT other) FILTER (WHERE kind = 'address') AS n_shared_address,
    count(DISTINCT other) FILTER (WHERE kind = 'file') AS n_shared_file,
    count(DISTINCT other) FILTER (WHERE kind = 'file_tender') AS n_shared_file_same_tender,
    count(DISTINCT other) AS n_identity_links
  FROM (SELECT firm_a AS firm, firm_b AS other, kind FROM ident_all WHERE first_date <= TIMESTAMP '{T}'
        UNION ALL SELECT firm_b, firm_a, kind FROM ident_all WHERE first_date <= TIMESTAMP '{T}')
  GROUP BY firm),
reg AS (SELECT edrpou, mode(firm_region) AS firm_region, mode(cpv2) AS main_cpv2 FROM w GROUP BY 1)
SELECT base.*, scr.* EXCLUDE (edrpou), idl.* EXCLUDE (edrpou), tff.* EXCLUDE (edrpou),
       pairs.* EXCLUDE (edrpou), idp.* EXCLUDE (edrpou), reg.* EXCLUDE (edrpou)
FROM base LEFT JOIN scr USING (edrpou) LEFT JOIN idl USING (edrpou) LEFT JOIN tff USING (edrpou)
LEFT JOIN pairs USING (edrpou) LEFT JOIN idp USING (edrpou) LEFT JOIN reg USING (edrpou)
WHERE base.n_bids >= {min_bids}
ORDER BY edrpou
"""

COUNT_ZERO = ["n_lots_identity_linked", "n_tenders_same_file", "n_partners_3plus", "top_partner_lots",
              "n_shared_email", "n_shared_phone", "n_shared_person", "n_shared_address", "n_shared_file",
              "n_shared_file_same_tender", "n_identity_links", "n_screened_lots"]


# ───────────────────────────── 3. firm graph + hand-crafted graph stats ─────────────────────────────
NBR_COLS = ["share_close_loser", "share_low_cv_lots", "dq_rate", "share_wins_not_cheapest", "n_identity_links",
            "win_rate", "partner_win_asym"]


def build_graph(c, T: str, lo: str, firms: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    idx = pd.Series(np.arange(len(firms)), index=firms.edrpou)
    cob = c.execute(f"""
        SELECT firm_a, firm_b, count(*) AS w, avg(a_won) AS a_win, avg(b_won) AS b_win,
               avg(((a_won + b_won) = 0)::INT) AS none_won, median(rel_gap) AS med_rel_gap
        FROM pair_lots WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}'
        GROUP BY 1, 2 HAVING count(*) >= 2""").df()
    idn = c.execute(f"""
        SELECT firm_a, firm_b, list(DISTINCT kind) AS kinds FROM ident_all
        WHERE first_date <= TIMESTAMP '{T}' GROUP BY 1, 2""").df()
    cob = cob[cob.firm_a.isin(idx.index) & cob.firm_b.isin(idx.index)].reset_index(drop=True)
    idn = idn[idn.firm_a.isin(idx.index) & idn.firm_b.isin(idx.index)].reset_index(drop=True)
    n = len(firms)
    ca, cb = idx[cob.firm_a].to_numpy(), idx[cob.firm_b].to_numpy()
    ia, ib = idx[idn.firm_a].to_numpy(), idx[idn.firm_b].to_numpy()

    # edge attributes
    cob_attr = np.stack([np.log1p(cob.w) / 4, cob.a_win, cob.b_win, cob.none_won,
                         np.clip(cob.med_rel_gap.fillna(0.3), 0, 1)], 1).astype(np.float32)
    kind_sets = idn.kinds.map(set)
    idn_attr = np.stack([kind_sets.map(lambda s, k=k: k in s) for k in KINDS], 1).astype(np.float32)
    np.savez_compressed(FEAT / f"graph_{T}.npz", n=n, cob_src=ca, cob_dst=cb, cob_attr=cob_attr,
                        idn_src=ia, idn_dst=ib, idn_attr=idn_attr)

    # hand-crafted graph statistics (for the tree/LR benchmark with graph features)
    g_c = ig.Graph(n=n, edges=list(zip(ca, cb)))
    g_c.es["weight"] = cob.w.astype(float).tolist()
    g_i = ig.Graph(n=n, edges=list(zip(ia, ib)))
    f = pd.DataFrame({"edrpou": firms.edrpou})
    f["cobid_degree"] = g_c.degree()
    f["cobid_wdegree"] = g_c.strength(weights="weight")
    f["cobid_clustering"] = np.nan_to_num(g_c.transitivity_local_undirected(mode="zero"))
    f["cobid_pagerank"] = np.array(g_c.pagerank(weights="weight")) * n
    f["cobid_core"] = g_c.coreness()
    memb = np.array(g_c.connected_components().membership)
    f["cobid_comp_size"] = np.bincount(memb)[memb]
    lei = g_c.community_leiden(objective_function="modularity", weights="weight", n_iterations=2)
    lm = np.array(lei.membership)
    f["leiden_size"] = np.bincount(lm)[lm]
    f["ident_degree"] = g_i.degree()
    im = np.array(g_i.connected_components().membership)
    f["ident_comp_size"] = np.bincount(im)[im]
    A = sp.coo_matrix((cob.w.astype(float), (ca, cb)), shape=(n, n))
    A = (A + A.T).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    for col in NBR_COLS:
        v = firms[col].astype(float).fillna(firms[col].astype(float).median()).to_numpy()
        f[f"nbr_{col}"] = np.where(deg > 0, A @ v / np.maximum(deg, 1e-9), np.nan)
    stats = {"firms": n, "cobid_edges": int(len(cob)), "ident_edges": int(len(idn)),
             "cobid_components": int(memb.max() + 1), "largest_cobid_component": int(np.bincount(memb).max()),
             "isolated_cobid": int((np.array(g_c.degree()) == 0).sum()),
             "leiden_communities": int(lm.max() + 1), "leiden_modularity": float(lei.modularity),
             "ident_nontrivial_components": int((np.bincount(im) > 1).sum()),
             "ident_kind_counts": {k: int(idn_attr[:, i].sum()) for i, k in enumerate(KINDS)}}
    return f, stats


# ───────────────────────────── 4. bid sequences ─────────────────────────────
TOKEN_NUM = ["log_lot_value", "log_n_bidders", "log_rel_to_min", "rel_to_estimate", "rank_share", "won",
             "disqualified", "price_missing", "lot_cv", "lot_spread", "lot_pct_diff", "lot_log_rd", "rd_missing",
             "lot_screened", "winner_not_cheapest", "lot_any_dq", "rival_shares_identifier", "same_tender_file",
             "years_before_origin", "log_n_docs", "single_bidder", "cheapest", "close_loser", "round_1000"]
TOKEN_CAT = ["method", "cpv2", "region"]

SEQ_SQL = """
WITH w AS (
  SELECT b.*, row_number() OVER (PARTITION BY b.edrpou ORDER BY b.event_date DESC, b.tender_hash_id, b.lot_id) AS rn
  FROM bids b JOIN pop p USING (edrpou)
  WHERE b.event_date > TIMESTAMP '{lo}' AND b.event_date <= TIMESTAMP '{T}')
SELECT w.edrpou, w.rn,
  ln(1 + COALESCE(w.lot_value, 0)) / 20 AS log_lot_value,
  ln(w.n_bidders) / 3 AS log_n_bidders,
  COALESCE(ln(least(w.rel_to_min, 10)), 0) AS log_rel_to_min,
  COALESCE(least(w.rel_to_estimate, 3), 1) AS rel_to_estimate,
  COALESCE(w.price_rank * 1.0 / greatest(w.n_priced, 1), 0.5) AS rank_share,
  w.won, w.disqualified, (w.amount IS NULL)::INT AS price_missing,
  COALESCE(least(ls.cv, 1), 0) AS lot_cv, COALESCE(least(ls.spread, 3), 0) AS lot_spread,
  COALESCE(least(ls.pct_diff, 2), 0) AS lot_pct_diff, COALESCE(ln(1 + least(ls.rd, 50)) / 4, 0) AS lot_log_rd,
  (ls.rd IS NULL)::INT AS rd_missing, (ls.n IS NOT NULL)::INT AS lot_screened,
  COALESCE(ls.winner_not_cheapest, 0) AS winner_not_cheapest, COALESCE(ls.any_dq, 0) AS lot_any_dq,
  (lfi.edrpou IS NOT NULL)::INT AS rival_shares_identifier,
  (tff.edrpou IS NOT NULL)::INT AS same_tender_file,
  date_diff('day', w.event_date, TIMESTAMP '{T}') / 365.25 AS years_before_origin,
  ln(1 + COALESCE(w.n_docs, 0)) / 4 AS log_n_docs,
  (w.n_bidders = 1)::INT AS single_bidder,
  (w.price_rank = 1 AND w.n_priced >= 2)::INT AS cheapest,
  (w.won = 0 AND w.n_priced >= 2 AND w.rel_to_min BETWEEN 1.0001 AND 1.03)::INT AS close_loser,
  (w.amount IS NOT NULL AND w.amount % 1000 = 0)::INT AS round_1000,
  CASE WHEN w.method = 'priceQuotation' THEN 1 WHEN w.method = 'belowThreshold' THEN 2
       WHEN w.method LIKE 'aboveThreshold%' THEN 3 ELSE 4 END AS method,
  w.cpv2, w.buyer_region AS region
FROM w
LEFT JOIN lot_screens ls USING (tender_hash_id, lot_id)
LEFT JOIN lot_firm_ident lfi ON lfi.tender_hash_id = w.tender_hash_id AND lfi.lot_id = w.lot_id AND lfi.edrpou = w.edrpou
LEFT JOIN tender_firm_file tff ON tff.tender_hash_id = w.tender_hash_id AND tff.edrpou = w.edrpou
WHERE w.rn <= {L}
"""


def build_sequences(c, T: str, lo: str, firms: pd.DataFrame, vocab: dict) -> dict:
    c.register("pop", firms[["edrpou"]])
    s = c.execute(SEQ_SQL.format(T=T, lo=lo, L=L)).df()
    c.unregister("pop")
    idx = pd.Series(np.arange(len(firms)), index=firms.edrpou)
    row = idx[s.edrpou].to_numpy()
    pos = s.rn.to_numpy() - 1                    # 0 = most recent bid
    X = np.zeros((len(firms), L, len(TOKEN_NUM)), np.float16)
    X[row, pos] = s[TOKEN_NUM].astype(float).fillna(0).to_numpy(np.float32)
    C = np.zeros((len(firms), L, len(TOKEN_CAT)), np.int16)       # 0 = padding / unknown
    C[row, pos, 0] = s.method.to_numpy()
    C[row, pos, 1] = s.cpv2.map(vocab["cpv2"]).fillna(len(vocab["cpv2"]) + 1).to_numpy()
    C[row, pos, 2] = s.region.map(vocab["region"]).fillna(len(vocab["region"]) + 1).to_numpy()
    lengths = np.bincount(row, minlength=len(firms)).astype(np.int16)
    np.savez(FEAT / f"seq_{T}.npz", X=X, C=C, lengths=lengths)
    return {"tokens": int(len(s)), "mean_len": float(lengths.mean()), "share_truncated": float((lengths >= L).mean())}


# ───────────────────────────── driver ─────────────────────────────
def run() -> None:
    c = duck()
    sizes = build_tables(c)
    dec = decisions()
    # categorical vocabularies (fixed from all data: they carry no label information)
    cpv = c.execute("SELECT cpv2, count(*) n FROM bids WHERE cpv2 IS NOT NULL GROUP BY 1 ORDER BY 2 DESC").df()
    reg = c.execute("SELECT buyer_region r, count(*) n FROM bids WHERE buyer_region IS NOT NULL GROUP BY 1 ORDER BY 2 DESC").df()
    vocab = {"cpv2": {k: i + 1 for i, k in enumerate(cpv.cpv2[cpv.n >= 500])},
             "region": {k: i + 1 for i, k in enumerate(reg.r[reg.n >= 500])}}
    (FEAT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=0))
    summary = {}
    for T in ORIGINS:
        lo, E = window_start(T), label_end(T)
        log(f"origin {T}: window ({lo}, {T}], labels ({T}, {E}]")
        firms = c.execute(FIRM_SQL.format(T=T, lo=lo, min_bids=CFG["population"]["min_bids_in_window"])).df()
        for col in COUNT_ZERO:
            firms[col] = firms[col].fillna(0)
        gfeat, gstats = build_graph(c, T, lo, firms)
        firms = firms.merge(gfeat, on="edrpou", how="left")
        lab = label_frame(firms.edrpou, T, E, dec)
        firms = firms.merge(lab, on="edrpou", how="left")
        firms["origin"] = T
        firms.to_parquet(FEAT / f"firm_{T}.parquet", index=False)
        sstats = build_sequences(c, T, lo, firms, vocab)
        pop = firms[firms.seed_sanctioned == 0]
        summary[T] = {"label_end": E, "window_start": lo, "firms": int(len(firms)), "population": int(len(pop)),
                      "already_sanctioned": int(firms.seed_sanctioned.sum()), "positives": int(pop.y.sum()),
                      "base_rate": float(pop.y.mean()), "positive_components": int(pop.loc[pop.y == 1, "comp"].nunique()),
                      "graph": gstats, "sequence": sstats}
        manifest("build", origin=T, sha256=sha256(FEAT / f"firm_{T}.parquet"), **summary[T])
        log(f"  {json.dumps({k: v for k, v in summary[T].items() if k != 'graph'})}")
        log(f"  graph {gstats}")
    update_metrics("build_tables", sizes)
    update_metrics("populations", summary)


# ───────────────────────────── "today" origin (no labels yet) for the live screening layer ─────────────────────────────
NOW = "2026-09-21"


def run_now() -> None:
    """Features, sequences and graph at NOW for scoring only. Bids are re-read from the interim table built by run()."""
    c = duck()
    c.execute(f"CREATE OR REPLACE TABLE bids AS SELECT * FROM read_parquet('{INT / 'bids.parquet'}')")
    c.execute(f"CREATE OR REPLACE TABLE lot_screens AS SELECT * FROM read_parquet('{INT / 'lot_screens.parquet'}')")
    c.execute(f"CREATE OR REPLACE TABLE ident_all AS SELECT * FROM read_parquet('{INT / 'identity_pairs.parquet'}')")
    # tables only build_tables() keeps in memory: rebuild the two per-lot identity flags and pair_lots
    c.execute(f"""
    CREATE OR REPLACE TABLE ident_long AS
    SELECT tender_hash_id, lot_id, edrpou, kind, h FROM (
      SELECT tender_hash_id, lot_id, edrpou, 'email' AS kind, email_h AS h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, 'phone', phone1_h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, 'phone', phone2_h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, 'person', person_h FROM bids UNION ALL
      SELECT tender_hash_id, lot_id, edrpou, 'address', address_h FROM bids) WHERE h IS NOT NULL;
    CREATE OR REPLACE TABLE ident_ok AS SELECT kind, h FROM ident_long GROUP BY ALL HAVING count(DISTINCT edrpou) BETWEEN 2 AND {BP};
    CREATE OR REPLACE TABLE lot_firm_ident AS
    WITH x AS (SELECT DISTINCT i.tender_hash_id, i.lot_id, i.edrpou, i.kind, i.h FROM ident_long i JOIN ident_ok USING (kind, h)),
    g AS (SELECT tender_hash_id, lot_id, kind, h FROM x GROUP BY ALL HAVING count(DISTINCT edrpou) >= 2)
    SELECT DISTINCT x.tender_hash_id, x.lot_id, x.edrpou FROM x JOIN g USING (tender_hash_id, lot_id, kind, h);
    CREATE OR REPLACE TABLE tender_file AS
    SELECT DISTINCT l.tender_hash_id, l.file_h, l.edrpou FROM read_parquet('{RAW}/doc_links_same_tender.parquet') l
    ANTI JOIN read_parquet('{RAW}/buyer_doc_hashes.parquet') bd USING (file_h) WHERE length(l.edrpou) IN (8, 10);
    CREATE OR REPLACE TABLE tender_firm_file AS
    SELECT DISTINCT a.tender_hash_id, a.edrpou FROM tender_file a JOIN tender_file b
      ON a.tender_hash_id = b.tender_hash_id AND a.file_h = b.file_h AND a.edrpou <> b.edrpou;
    CREATE OR REPLACE TABLE pair_lots AS
    SELECT a.edrpou AS firm_a, b.edrpou AS firm_b, a.event_date, a.won AS a_won, b.won AS b_won,
           abs(ln(a.rel_to_min) - ln(b.rel_to_min)) AS rel_gap
    FROM bids a JOIN bids b ON a.tender_hash_id = b.tender_hash_id AND a.lot_id = b.lot_id AND a.edrpou < b.edrpou
    WHERE a.n_bidders BETWEEN 2 AND 30 AND a.event_date > TIMESTAMP '{window_start(NOW)}';
    """)
    vocab = json.loads((FEAT / "vocab.json").read_text())
    T, lo = NOW, window_start(NOW)
    firms = c.execute(FIRM_SQL.format(T=T, lo=lo, min_bids=CFG["population"]["min_bids_in_window"])).df()
    for col in COUNT_ZERO:
        firms[col] = firms[col].fillna(0)
    gfeat, gstats = build_graph(c, T, lo, firms)
    firms = firms.merge(gfeat, on="edrpou", how="left").merge(label_frame(firms.edrpou, T, T, decisions()), on="edrpou")
    firms["origin"] = T
    firms.to_parquet(FEAT / f"firm_{T}.parquet", index=False)
    sstats = build_sequences(c, T, lo, firms, vocab)
    log(f"NOW origin {T}: {len(firms):,} firms, {int((firms.seed_sanctioned == 0).sum()):,} screenable; graph {gstats}; seq {sstats}")
