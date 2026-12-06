"""
Stage `explorer`: data for the interactive Investigation Explorer (webapp).

Two layers
  now      origin 2026-09-21 (no labels yet): the final CartelNet scores every active firm ("today's" screen)
  backtest origin 2024-12-31 (locked test): scores + who AMCU sanctioned in 2025-26

For each layer: the riskiest firms, their identity-linked and strongest co-bidding partners, and the buyers they
sell to, as a node/edge list with communities; a per-firm dossier (bid strip with Transformer attention, top
reasons, rotation counts). Case replays: anonymised sanctioned cases with their joint tenders over time.

Naming policy (two outputs)
  explorer_public.json  pseudonymous ids; names shown only for firms already in AMCU's public register
                         (decision on or before the layer's origin); sole traders always masked
  explorer_named.json   local only: 8-digit company codes (EDRPOU) for every company and register names
                         where available; sole traders (10-digit personal tax numbers) masked
"""
from __future__ import annotations

import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from .build import NOW, TOKEN_NUM
from .common import FEAT, FINAL, INT, LAB, MOD, ROOT, SCO, TAB, TEST, duck, log, window_start
from .data import ALL, Preprocessor, load_origin, panel
from .dl import DEV, Prepared, build_model, predict

TOP_FIRMS = 260          # risk seeds per layer
MAX_PARTNERS = 6         # strongest co-bid partners added per seed
MAX_BUYERS = 3           # buyers added per supplier


def pseudo(code: str, kind: str) -> str:
    return ("S-" if kind == "s" else "B-") + hashlib.sha256(f"cap|{code}".encode()).hexdigest()[:6].upper()


def reg_names(T: str) -> dict:
    d = pd.read_parquet(LAB / "amcu_decisions.parquet")[["edrpou", "firm_name", "decision_date"]]
    d = d[pd.to_datetime(d.decision_date) <= pd.Timestamp(T)]
    return d.dropna(subset=["firm_name"]).drop_duplicates("edrpou").set_index("edrpou").firm_name.to_dict()


def score_layer(T: str):
    """CartelNet final model (and LightGBM) scores + attention for every screenable firm at origin T."""
    ck = torch.load(MOD / "D4_cartelnet_final.pt", map_location="cpu", weights_only=False)
    pre = Preprocessor().fit(panel(FINAL), ck["cols"])
    p = Prepared(load_origin(T, pre), ck["arch"], ck["use_ident"], DEV)
    model = build_model(ck["arch"], ck["cfg"], p.x.shape[1], ck["use_ident"]).to(DEV)
    model.load_state_dict(ck["state"])
    logit = predict(model, p, DEV)
    f = p.o.frame.iloc[p.pop_idx].reset_index(drop=True)
    f["cn_logit"] = logit
    f["risk_pct"] = pd.Series(logit).rank(pct=True).to_numpy()
    gbm = lgb.Booster(model_file=str(MOD / "B5_lightgbm_final.txt"))
    f["gbm_pct"] = pd.Series(gbm.predict(f[ALL])).rank(pct=True).to_numpy()
    return f, model, p


def bid_strips(model, p: Prepared, rows: np.ndarray) -> dict[int, list]:
    """Last ≤ 40 bids per firm: [won, close_loser, identity flag, same-tender file, log rel price, attention]."""
    _, attn = predict(model, p, DEV, idx=rows, return_attn=True)
    A = np.concatenate([np.pad(a, ((0, 0), (0, 128 - a.shape[1]))) for a in attn])
    out = {}
    cols = [TOKEN_NUM.index(c) for c in ("won", "close_loser", "rival_shares_identifier", "same_tender_file",
                                         "log_rel_to_min", "years_before_origin")]
    for i, r in enumerate(rows):
        L = min(int(p.o.lengths[r]), 40)
        tok = p.o.seq_x[r, :L][:, cols].astype(float)
        w = A[i, :L] / max(A[i, :int(p.o.lengths[r])].max(), 1e-9)
        out[int(r)] = [[int(t[0]), int(t[1]), int(t[2]), int(t[3]), round(t[4], 3), round(t[5], 2), round(float(a), 3)]
                       for t, a in zip(tok, w)]
    return out


REASONS = [("n_shared_file_same_tender", "identical bid files with a rival in the same tender"),
           ("n_shared_phone", "shares a phone number with other bidders"),
           ("n_shared_email", "shares an e-mail address with other bidders"),
           ("n_shared_address", "shares a street address with other bidders"),
           ("n_shared_person", "shares a contact person with other bidders"),
           ("n_lots_identity_linked", "bids in lots against identity-linked rivals"),
           ("top_partner_share", "bids repeatedly with the same partner"),
           ("partner_win_asym", "wins and losses with partners are lopsided (rotation)"),
           ("share_close_loser", "often loses by less than 3%"),
           ("share_lots_winner_not_cheapest", "lots where the winner was not the cheapest"),
           ("dq_rate", "high disqualification rate"), ("share_single_bid", "many single-bidder lots"),
           ("win_rate", "high win rate"), ("n_bids", "very active bidder")]


def reasons(f: pd.DataFrame, ref: pd.DataFrame) -> list[list[str]]:
    pct = {c: ref[c].rank(pct=True) for c, _ in REASONS}
    out = []
    for i in range(len(f)):
        cand = []
        for c, text in REASONS:
            v = f[c].iloc[i]
            if pd.isna(v) or v <= 0:
                continue
            q = float((ref[c] <= v).mean())
            if q >= 0.9:
                cand.append((q, f"{text} (top {max(1, round((1 - q) * 100))}%)"))
        out.append([t for _, t in sorted(cand, reverse=True)[:4]])
    return out


def build_layer(T: str, label_known: bool):
    f, model, p = score_layer(T)
    g = np.load(FEAT / f"graph_{T}.npz")
    allf = p.o.frame.reset_index(drop=True)
    idx_of = pd.Series(np.arange(len(allf)), index=allf.edrpou)
    # seeds: the riskiest firms by either model (CartelNet and LightGBM, the best model on the locked test)
    seeds = list(dict.fromkeys(f.nlargest(TOP_FIRMS // 2, "cn_logit").edrpou.tolist() +
                               f.nlargest(TOP_FIRMS // 2, "gbm_pct").edrpou.tolist()))
    seed_ix = set(idx_of[seeds])
    keep = set(seed_ix)
    # identity neighbours of seeds
    ia, ib = g["idn_src"], g["idn_dst"]
    for a, b in zip(ia, ib):
        if a in seed_ix or b in seed_ix:
            keep.update((int(a), int(b)))
    # strongest co-bid partners of seeds
    ca, cb, cw = g["cob_src"], g["cob_dst"], g["cob_attr"]
    cob = pd.DataFrame({"a": ca, "b": cb, "w": np.expm1(cw[:, 0] * 4).round(), "a_win": cw[:, 1], "b_win": cw[:, 2]})
    both = pd.concat([cob.rename(columns={"a": "u", "b": "v"}), cob.rename(columns={"a": "v", "b": "u"})])
    top = both[both.u.isin(seed_ix)].sort_values("w", ascending=False).groupby("u").head(MAX_PARTNERS)
    keep.update(top.v.astype(int).tolist())
    keep = sorted(keep)
    if len(keep) > 1400:
        keep = sorted(seed_ix | set(sorted(set(keep) - seed_ix)[:1400 - len(seed_ix)]))
    kset = set(keep)
    edges = []
    for a, b, att in zip(ia, ib, g["idn_attr"]):
        if a in kset and b in kset:
            kinds = [k for k, v in zip(["email", "phone", "person", "address", "file", "file_tender"], att) if v > 0]
            edges.append({"s": int(a), "t": int(b), "type": "identity", "kinds": kinds})
    cc = cob[cob.a.isin(kset) & cob.b.isin(kset) & (cob.w >= 3)]
    for r in cc.itertuples():
        edges.append({"s": int(r.a), "t": int(r.b), "type": "cobid", "w": int(r.w), "a_win": round(float(r.a_win), 2),
                      "b_win": round(float(r.b_win), 2)})
    # buyers: lots each kept supplier bid on per buyer within the window
    c = duck()
    lo = window_start(T)
    sup = allf.edrpou.iloc[keep]
    c.register("sup", pd.DataFrame({"edrpou": sup.to_numpy()}))
    fb = c.execute(f"""SELECT edrpou, buyer_edrpou, count(*) AS lots, sum(won) AS wins, any_value(buyer_region) AS region
        FROM read_parquet('{INT / 'bids.parquet'}') JOIN sup USING (edrpou)
        WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}' AND buyer_edrpou IS NOT NULL
        GROUP BY 1, 2""").df()
    fb = fb.sort_values("lots", ascending=False).groupby("edrpou").head(MAX_BUYERS)
    buyers = fb.groupby("buyer_edrpou").agg(lots=("lots", "sum"), region=("region", "first")).reset_index()
    bidx = {b: len(keep) + i for i, b in enumerate(buyers.buyer_edrpou)}
    for r in fb.itertuples():
        edges.append({"s": int(idx_of[r.edrpou]), "t": bidx[r.buyer_edrpou], "type": "sells", "w": int(r.lots),
                      "wins": int(r.wins)})
    # node table
    sub = allf.iloc[keep].reset_index(drop=True)
    sc = f.set_index("edrpou")
    rs = reasons(sub, f)
    strips = bid_strips(model, p, np.array([k for k in keep if allf.seed_sanctioned.iloc[k] == 0][:600]))
    names_now = reg_names(T)
    nodes = []
    for j, k in enumerate(keep):
        r = sub.iloc[j]
        e = r.edrpou
        in_pop = e in sc.index
        node = {"i": k, "kind": "s", "code": e, "risk": round(float(sc.risk_pct[e]), 4) if in_pop else None,
                "gbm": round(float(sc.gbm_pct[e]), 4) if in_pop else None, "seed": k in seed_ix,
                "bids": int(r.n_bids), "win": round(float(r.win_rate), 3), "cpv": r.main_cpv2, "region": r.firm_region,
                "ident": int(r.n_identity_links), "file_tender": int(r.n_shared_file_same_tender),
                "sole": len(e) == 10, "registered": bool(r.seed_sanctioned), "reg_name": names_now.get(e),
                "reasons": rs[j], "strip": strips.get(int(k))}
        if label_known:
            node["sanctioned_after"] = bool(r.y)
            node["first_post"] = str(r.first_post)[:10] if r.y else None
        nodes.append(node)
    for b, i in bidx.items():
        br = buyers[buyers.buyer_edrpou == b].iloc[0]
        nodes.append({"i": i, "kind": "b", "code": b, "lots": int(br.lots), "region": br.region})
    # communities on the supplier subgraph (for colouring / filtering)
    import igraph as ig
    remap = {k: n for n, k in enumerate(keep)}
    G = ig.Graph(n=len(keep), edges=[(remap[e["s"]], remap[e["t"]]) for e in edges if e["type"] != "sells"])
    comm = G.connected_components().membership
    for nd in nodes:
        if nd["kind"] == "s":
            nd["comm"] = comm[remap[nd["i"]]]
    return {"origin": T, "label_known": label_known, "nodes": nodes, "edges": edges,
            "summary": {"screened": int(len(f)), "seeds": len(seeds), "nodes": len(nodes), "edges": len(edges),
                        "suppliers": len(keep), "buyers": len(bidx)}}


def case_replays(n_cases: int = 4) -> list[dict]:
    """Sanctioned 2025-26 cases (test positives) with ≥ 2 members in the test population, the members' risk percentile
    at the 2022 and 2024 origins, and their joint tenders 2022-2024."""
    te = pd.read_parquet(SCO / "test__D4_cartelnet.parquet").set_index("edrpou").score.rank(pct=True)
    va = pd.read_parquet(SCO / "val__D4_cartelnet.parquet").set_index("edrpou").score.rank(pct=True)
    from .data import population
    t = population(TEST)
    pos = t[t.y == 1].copy()
    pos["pct24"] = pos.edrpou.map(te)
    pos["pct22"] = pos.edrpou.map(va)
    g = pos.groupby("comp").agg(n=("edrpou", "size"), mean_pct=("pct24", "mean"), first=("first_post", "min"),
                                office=("office", "first")).reset_index()
    g = g[g.n >= 2].sort_values("mean_pct", ascending=False)
    picks = pd.concat([g.head(n_cases - 1), g[g.mean_pct < 0.6].head(1)])   # include one the model missed
    c = duck()
    names = reg_names("2026-09-21")
    out = []
    for r in picks.itertuples():
        mem = pos[pos.comp == r.comp]
        codes = mem.edrpou.tolist()
        c.register("m", pd.DataFrame({"edrpou": codes}))
        lots = c.execute(f"""
            WITH x AS (SELECT tender_hash_id, lot_id FROM read_parquet('{INT / 'bids.parquet'}') JOIN m USING (edrpou)
                       WHERE event_date > TIMESTAMP '2021-12-31' AND event_date <= TIMESTAMP '{TEST}'
                       GROUP BY 1, 2 HAVING count(DISTINCT edrpou) >= 2)
            SELECT b.tender_hash_id || b.lot_id AS lot, b.event_date, b.edrpou, b.won, b.rel_to_min, b.n_bidders, b.lot_value,
                   b.cpv2, (b.edrpou IN (SELECT edrpou FROM m)) AS member
            FROM read_parquet('{INT / 'bids.parquet'}') b JOIN x USING (tender_hash_id, lot_id) ORDER BY b.event_date""").df()
        mem_ids = {e: f"Firm {chr(65 + i)}" for i, e in enumerate(codes)}
        lots_out = []
        for lot, gg in lots.groupby("lot", sort=False):
            lots_out.append({"date": str(gg.event_date.iloc[0])[:10], "value": float(gg.lot_value.iloc[0] or 0),
                             "cpv": gg.cpv2.iloc[0], "n": int(gg.n_bidders.iloc[0]),
                             "bids": [{"who": mem_ids.get(e, "outsider"), "won": int(w),
                                       "rel": None if pd.isna(rr) else round(float(rr), 4)}
                                      for e, w, rr in zip(gg.edrpou, gg.won, gg.rel_to_min)]})
        out.append({"case": f"Case {len(out) + 1}", "office": r.office, "decision_date": str(r.first)[:10],
                    "members": [{"label": mem_ids[e], "pct2022": None if pd.isna(a) else round(float(a), 4),
                                 "pct2024": round(float(b), 4), "name": names.get(e) if len(e) == 8 else None,
                                 "bids": int(nb), "ident": int(il), "file_tender": int(ft)}
                                for e, a, b, nb, il, ft in zip(mem.edrpou, mem.pct22, mem.pct24, mem.n_bids,
                                                               mem.n_identity_links, mem.n_shared_file_same_tender)],
                    "lots": lots_out[-120:], "n_joint_lots": len(lots_out)})
    return out


def clean(o):
    """JSON-safe: NaN/inf -> None (browsers reject NaN in JSON)."""
    import math
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def publish_view(layer: dict, named: bool) -> dict:
    L = json.loads(json.dumps(layer))
    for nd in L["nodes"]:
        code = nd.pop("code")
        if nd["kind"] == "b":
            nd["label"] = (f"Buyer {code}" if named else pseudo(code, "b"))
            continue
        name = nd.pop("reg_name", None)
        if nd.get("sole"):
            nd["label"] = pseudo(code, "s") + " (sole trader)"
            nd["name"] = None
        elif named:
            nd["label"] = f"EDRPOU {code}"
            nd["name"] = name
        else:
            nd["label"] = pseudo(code, "s")
            nd["name"] = name if nd.get("registered") else None   # public register only
    return L


def run() -> None:
    log("explorer: backtest layer (2024 origin)")
    back = build_layer(TEST, True)
    log("explorer: today layer (2026-09-21 origin)")
    now = build_layer(NOW, False)
    cases = case_replays()
    for named in (False, True):
        out = {"layers": {"now": publish_view(now, named), "backtest": publish_view(back, named)}, "cases": cases,
               "named": named}
        if not named:
            for cse in out["cases"]:
                for m in cse["members"]:
                    pass   # sanctioned firms are in AMCU's public register; names kept
        p = ROOT / "webapp" / ("explorer_named.json" if named else "explorer_public.json")
        p.write_text(json.dumps(clean(json.loads(json.dumps(out, default=str))), separators=(",", ":"), ensure_ascii=False,
                                allow_nan=False))
        log(f"wrote {p.name} ({p.stat().st_size / 1e6:.1f} MB): now {now['summary']} | backtest {back['summary']}")
