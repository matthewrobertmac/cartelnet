"""
Stage `lab`: data for the Network Lab (webapp/lab.html), an exploratory workbench over the supplier–buyer network.

For each layer (backtest origin 2024-12-31 with known 2025-26 outcomes; today 2026-09-21) it builds:
  * pair evidence for every co-bidding pair (>= 3 shared lots in the 3-year window): lots, wins of each side, lots
    neither won, median log price gap, first/last joint lot;
  * identity edges (shared e-mail/phone/person/address, reused file, identical file in the same tender);
  * officer edges from the Unified State Register (two firms sharing a head, founder, beneficiary or signer; names
    attached to > OFFICER_CAP of our firms are treated as common names and dropped);
  * supplier -> buyer edges with each supplier's share of the buyer's competitive lots;
  * nine pattern detectors, each returning ranked instances with members and a plain-language explanation;
  * communities (connected components of the strong-evidence graph, then Leiden on the co-bid graph).
Outputs: webapp/lab_public.json (pseudonymous; officers pseudonymous; names only for firms already in AMCU's public
register) and webapp/lab_named.json (LOCAL ONLY: company and buyer names from the EDR, officer names).
"""
from __future__ import annotations

import hashlib
import json

import igraph as ig
import numpy as np
import pandas as pd

from .build import NOW
from .common import INT, ROOT, TEST, duck, log, window_start
from .data import population
from .explorer import clean, reg_names
from .labels import decisions

EDR = ROOT / "data" / "edr"
OFFICER_CAP = 8
MAX_SUPPLIERS = 3500
PER_PATTERN = 120


def pz(code: str, p: str) -> str:
    return f"{p}-" + hashlib.sha256(f"cap|{code}".encode()).hexdigest()[:6].upper()


def scores(T: str) -> pd.DataFrame:
    """Risk percentiles at origin T: test scores for the backtest, explorer scoring for today."""
    if T == TEST:
        from .common import SCO
        f = population(T)[["edrpou"]]
        for m, col in (("B5_lightgbm", "gbm"), ("D4_cartelnet", "cn"), ("D3_firm_gnn", "gnn")):
            s = pd.read_parquet(SCO / f"test__{m}.parquet").set_index("edrpou").score
            f[col] = f.edrpou.map(s.rank(pct=True))
        return f
    from .explorer import score_layer
    f, _, _ = score_layer(T)
    return f[["edrpou"]].assign(gbm=f.gbm_pct.to_numpy(), cn=f.risk_pct.to_numpy(), gnn=np.nan)


def build_layer(T: str, label_known: bool, edr_f: pd.DataFrame, edr_p: pd.DataFrame) -> dict:
    lo = window_start(T)
    c = duck()
    b = f"read_parquet('{INT / 'bids.parquet'}')"
    log(f"lab {T}: pair evidence")
    pairs = c.execute(f"""
        WITH w AS (SELECT tender_hash_id, lot_id, edrpou, won, rel_to_min, event_date, n_bidders, buyer_edrpou
                   FROM {b} WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}' AND n_bidders BETWEEN 2 AND 30)
        SELECT a.edrpou AS a, bb.edrpou AS b, count(*) AS lots, sum(a.won) AS a_wins, sum(bb.won) AS b_wins,
               sum(((a.won + bb.won) = 0)::INT) AS none_won, median(abs(ln(a.rel_to_min) - ln(bb.rel_to_min))) AS gap,
               min(a.event_date)::DATE AS first, max(a.event_date)::DATE AS last, count(DISTINCT a.buyer_edrpou) AS buyers,
               avg(a.n_bidders) AS mean_bidders
        FROM w a JOIN w bb ON a.tender_hash_id = bb.tender_hash_id AND a.lot_id = bb.lot_id AND a.edrpou < bb.edrpou
        GROUP BY 1, 2 HAVING count(*) >= 3""").df()
    for col in ("lots", "a_wins", "b_wins", "none_won", "buyers"):
        pairs[col] = pairs[col].astype(int)
    firm = c.execute(f"""
        SELECT edrpou, count(*) AS bids, sum(won) AS wins, avg(won) AS win_rate,
               ln(1 + COALESCE(sum(CASE WHEN won = 1 THEN amount END), 0)) AS log_won, mode(cpv2) AS cpv, mode(buyer_region) AS region,
               count(DISTINCT buyer_edrpou) AS n_buyers, min(event_date)::DATE AS first, max(event_date)::DATE AS last
        FROM {b} WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}' GROUP BY 1""").df()
    sells = c.execute(f"""
        WITH w AS (SELECT buyer_edrpou, edrpou, tender_hash_id, lot_id, won FROM {b}
                   WHERE event_date > TIMESTAMP '{lo}' AND event_date <= TIMESTAMP '{T}' AND n_bidders >= 2 AND buyer_edrpou IS NOT NULL),
        bl AS (SELECT buyer_edrpou, count(DISTINCT tender_hash_id || lot_id) AS buyer_lots FROM w GROUP BY 1)
        SELECT w.edrpou, w.buyer_edrpou AS buyer, count(*) AS lots, sum(won) AS wins, any_value(bl.buyer_lots) AS buyer_lots
        FROM w JOIN bl USING (buyer_edrpou) GROUP BY 1, 2 HAVING count(*) >= 3""").df()
    for col in ("lots", "wins", "buyer_lots"):
        sells[col] = sells[col].astype(int)
    sells["share_won"] = sells.wins / sells.buyer_lots
    ident = c.execute(f"""SELECT firm_a AS a, firm_b AS b, list(DISTINCT kind) AS kinds FROM read_parquet('{INT / 'identity_pairs.parquet'}')
                          WHERE first_date <= TIMESTAMP '{T}' GROUP BY 1, 2""").df()
    sc = scores(T)
    dec = decisions()
    first_dec = dec.groupby("edrpou").decision_date.min()
    pop_codes = set(population(T).edrpou) if T == TEST else set(sc.edrpou)
    firm = firm[firm.edrpou.isin(pop_codes) | firm.edrpou.isin(first_dec.index)]
    firm = firm.merge(sc, on="edrpou", how="left")
    fd = firm.edrpou.map(first_dec)
    firm["sanctioned_before"] = fd <= pd.Timestamp(T)
    firm["sanctioned_after"] = (fd > pd.Timestamp(T)) if label_known else False
    firm["first_post"] = np.where(firm.sanctioned_after, fd.dt.strftime("%Y-%m-%d"), None)
    known = set(firm.edrpou)
    pairs = pairs[pairs.a.isin(known) & pairs.b.isin(known)]
    ident = ident[ident.a.isin(known) & ident.b.isin(known)]

    # officers: persons tied to 2..OFFICER_CAP of our firms
    bad = edr_p.person.str.startswith("ПРИЧИНА") | edr_p.person.str.contains(r'["«»]|МІНІСТЕРСТВО|РАДА|УПРАВЛІННЯ|ДЕПАРТАМЕНТ|ВІДСУТН', regex=True)
    edr_p = edr_p[~bad]
    p = edr_p[edr_p.edrpou.isin(known)]
    cnt = edr_p.groupby("person").edrpou.nunique()
    p = p[p.person.map(cnt).between(2, OFFICER_CAP)]
    off = p.merge(p, on="person", suffixes=("_a", "_b"))
    off = off[off.edrpou_a < off.edrpou_b]
    off = (off.groupby(["edrpou_a", "edrpou_b"]).agg(persons=("person", lambda s: sorted(set(s))),
                                                     roles=("role_a", lambda s: sorted(set(s)))).reset_index()
           .rename(columns={"edrpou_a": "a", "edrpou_b": "b"}))

    # ── pattern detectors ──
    log(f"lab {T}: patterns")
    risk = firm.set_index("edrpou").gbm
    pats = {}
    rot = pairs[(pairs.lots >= 6) & (pairs.a_wins >= 0.25 * pairs.lots) & (pairs.b_wins >= 0.25 * pairs.lots)
                & ((pairs.a_wins + pairs.b_wins) >= 0.8 * pairs.lots)].copy()
    rot["score"] = rot.lots * np.minimum(rot.a_wins, rot.b_wins) / rot.lots
    pats["rotation"] = [{"members": [r.a, r.b], "score": float(r.score),
                         "why": f"Bid against each other in {r.lots} lots and won {r.a_wins} and {r.b_wins} of them: between them they took "
                                f"{(r.a_wins + r.b_wins) / r.lots:.0%} of their shared lots, alternating winners."}
                        for r in rot.nlargest(PER_PATTERN, "score").itertuples()]
    cov = []
    for r in pairs[pairs.lots >= 8].itertuples():
        for win, lose, ww, lw in ((r.a, r.b, r.a_wins, r.b_wins), (r.b, r.a, r.b_wins, r.a_wins)):
            if ww >= 0.85 * r.lots and lw <= 0.05 * r.lots:
                cov.append({"members": [win, lose], "score": float(r.lots), "roles": {win: "winner", lose: "cover"},
                            "why": f"In {r.lots} shared lots one firm won {ww} times and the other {lw}: a classic cover-bidding signature "
                                   f"(median price gap {np.expm1(r.gap or 0):.1%})."})
    pats["cover"] = sorted(cov, key=lambda d: -d["score"])[:PER_PATTERN]
    firm["bids"] = firm.bids.astype(int)
    firm["wins"] = firm.wins.astype(int)
    ph = firm[(firm.bids >= 15) & (firm.wins == 0)].copy()
    part = pd.concat([pairs[["a", "b", "lots"]], pairs.rename(columns={"a": "b", "b": "a"})[["a", "b", "lots"]]])
    top_partner = part.sort_values("lots", ascending=False).drop_duplicates("a").set_index("a")
    ph["partner"] = ph.edrpou.map(top_partner.b)
    ph["share"] = ph.edrpou.map(top_partner.lots) / ph.bids
    ph = ph[ph.share >= 0.4].nlargest(PER_PATTERN, "bids")
    pats["phantom"] = [{"members": [r.edrpou, r.partner], "score": float(r.bids), "roles": {r.edrpou: "phantom", r.partner: "partner"},
                        "why": f"Placed {r.bids} bids in three years and never won; {r.share:.0%} of them in lots against the same partner."}
                       for r in ph.itertuples()]

    def comps(edges: pd.DataFrame, min_size=2, max_size=30):
        if edges.empty:
            return []
        g = ig.Graph.TupleList(edges[["a", "b"]].itertuples(index=False), directed=False)
        return [[g.vs[i]["name"] for i in cc] for cc in g.connected_components() if min_size <= len(cc) <= max_size]
    cobid_set = set(map(tuple, pairs[["a", "b"]].to_numpy()))
    ft = ident[ident.kinds.map(lambda k: "file_tender" in k)]
    ft = ft[[tuple(x) in cobid_set for x in ft[["a", "b"]].to_numpy()]]
    rings = []
    for m in comps(ft):
        sub = pairs[pairs.a.isin(m) & pairs.b.isin(m)]
        rings.append({"members": m, "score": float(len(m) + sub.lots.sum() / 10),
                      "why": f"{len(m)} firms submitted byte-identical documents inside the same tenders; they co-bid in "
                             f"{int(sub.lots.sum())} lots together."})
    pats["file_ring"] = sorted(rings, key=lambda d: -d["score"])[:PER_PATTERN]
    oc = off[[tuple(x) in cobid_set for x in off[["a", "b"]].to_numpy()]]
    og = []
    for m in comps(oc):
        sub = pairs[pairs.a.isin(m) & pairs.b.isin(m)]
        og.append({"members": m, "score": float(sub.lots.sum()),
                   "why": f"{len(m)} firms that share a registered head, founder or beneficiary, yet bid against each other in "
                          f"{int(sub.lots.sum())} lots."})
    pats["officer"] = sorted(og, key=lambda d: -d["score"])[:PER_PATTERN]
    ct = ident[ident.kinds.map(lambda k: bool({"email", "phone"} & set(k)))]
    ct = ct[[tuple(x) in cobid_set for x in ct[["a", "b"]].to_numpy()]]
    cr = []
    for m in comps(ct):
        sub = pairs[pairs.a.isin(m) & pairs.b.isin(m)]
        cr.append({"members": m, "score": float(sub.lots.sum()),
                   "why": f"{len(m)} co-bidding firms that used the same e-mail address or phone number in their bids "
                          f"({int(sub.lots.sum())} shared lots)."})
    pats["contact_ring"] = sorted(cr, key=lambda d: -d["score"])[:PER_PATTERN]
    cap = sells[(sells.buyer_lots >= 15) & (sells.share_won >= 0.6)].copy()
    pats["capture"] = [{"members": [r.edrpou], "buyer": r.buyer, "score": float(r.share_won * np.log1p(r.buyer_lots)),
                        "why": f"Won {r.wins} of the buyer's {r.buyer_lots} competitive lots ({r.share_won:.0%}) in three years."}
                       for r in cap.nlargest(PER_PATTERN, "share_won").itertuples()]
    # who's next: unsanctioned firms tied by identity/officer evidence to a sanctioned firm
    sanc = set(firm.edrpou[firm.sanctioned_before])          # only sanctions known at the origin (no look-ahead)
    strong = pd.concat([ident[["a", "b"]], off[["a", "b"]]])
    nx = []
    for r in strong.itertuples():
        for s_, o in ((r.a, r.b), (r.b, r.a)):
            if s_ in sanc and o not in sanc and o in risk.index:
                nx.append((o, s_))
    nxd = pd.DataFrame(nx, columns=["firm", "sanctioned"]).groupby("firm").sanctioned.apply(lambda s: sorted(set(s))).reset_index()
    nxd["risk"] = nxd.firm.map(risk)
    nxd = nxd.sort_values("risk", ascending=False).head(PER_PATTERN)
    pats["next"] = [{"members": [r.firm] + r.sanctioned[:6], "score": float(r.risk or 0), "roles": {r.firm: "candidate"},
                     "why": f"Not sanctioned, but shares contacts, files or officers with {len(r.sanctioned)} firm(s) already sanctioned by the origin; "
                            f"LightGBM risk percentile {r.risk:.1%}."} for r in nxd.itertuples()]

    # ── node selection ──
    sel = set()
    for v in pats.values():
        for inst in v:
            sel.update(inst["members"])
    sel.update(firm.nlargest(400, "gbm").edrpou)
    nb = pd.concat([ident[["a", "b"]], off[["a", "b"]], pairs[pairs.lots >= 6][["a", "b"]]])
    hop = set(nb.b[nb.a.isin(sel)]) | set(nb.a[nb.b.isin(sel)])
    sel |= set(sorted(hop, key=lambda e: -(risk.get(e, 0) if pd.notna(risk.get(e, 0)) else 0))[:max(0, MAX_SUPPLIERS - len(sel))])
    core = set()
    for v in pats.values():
        for inst in v:
            core.update(inst["members"])
    if len(sel) > MAX_SUPPLIERS:
        rest = sorted(sel - core, key=lambda e: -(risk.get(e, 0) if pd.notna(risk.get(e, 0)) else 0))
        sel = core | set(rest[:max(0, MAX_SUPPLIERS - len(core))])
    F = firm[firm.edrpou.isin(sel)].copy()
    sel = set(F.edrpou)
    in_pat = set()
    for v in pats.values():
        for inst in v:
            m = inst["members"]
            in_pat.update((x, y) for x in m for y in m if x < y)
    E_c = pairs[pairs.a.isin(sel) & pairs.b.isin(sel)]
    E_c = E_c[(E_c.lots >= 5).to_numpy() | np.array([tuple(x) in in_pat for x in E_c[["a", "b"]].to_numpy()], dtype=bool)]
    E_i = ident[ident.a.isin(sel) & ident.b.isin(sel)]
    E_i = E_i[E_i.kinds.map(lambda k: set(k) != {"file"})]      # cross-tender file reuse alone is near-ubiquitous
    E_o = off[off.a.isin(sel) & off.b.isin(sel)]
    S = sells[sells.edrpou.isin(sel)].sort_values("lots", ascending=False).groupby("edrpou").head(4)
    S = pd.concat([S, sells[sells.edrpou.isin(sel) & sells.buyer.isin({d["buyer"] for d in pats["capture"]})]]).drop_duplicates(["edrpou", "buyer"])

    # communities on the strong graph (identity + officer + co-bid >= 6)
    g = ig.Graph.TupleList(pd.concat([E_i[["a", "b"]], E_o[["a", "b"]], E_c[E_c.lots >= 6][["a", "b"]]]).itertuples(index=False), directed=False)
    lei = g.community_leiden(objective_function="modularity", n_iterations=4)
    comm = {g.vs[i]["name"]: cid for cid, cl in enumerate(lei) for i in cl}
    F["comm"] = F.edrpou.map(comm).fillna(-1).astype(int)
    cs = (F[F.comm >= 0].groupby("comm").agg(size=("edrpou", "size"), mean_risk=("gbm", "mean"), max_risk=("gbm", "max"),
                                              sanc_before=("sanctioned_before", "sum"), sanc_after=("sanctioned_after", "sum"),
                                              cpv=("cpv", lambda s: s.mode().iloc[0] if len(s.mode()) else None),
                                              region=("region", lambda s: s.mode().iloc[0] if len(s.mode()) else None))
          .reset_index())
    cs = cs[cs["size"] >= 3].sort_values("mean_risk", ascending=False)
    pats["community"] = [{"members": F.edrpou[F.comm == r.comm].tolist()[:60], "comm": int(r.comm), "score": float(r.mean_risk or 0),
                          "why": f"Community of {r.size} tightly linked firms (identity, officers, frequent co-bidding); mean risk percentile "
                                 f"{(r.mean_risk or 0):.0%}; {int(r.sanc_before)} already sanctioned"
                                 + (f", {int(r.sanc_after)} sanctioned later" if label_known else "") + "."}
                         for r in cs.head(PER_PATTERN).itertuples()]
    for k in pats:
        pats[k] = [d for d in pats[k] if all(m in sel for m in d["members"])]

    officers = (edr_p[edr_p.edrpou.isin(sel)].groupby("edrpou")
                .apply(lambda d: [[r, p_] for r, p_ in zip(d.role, d.person)][:8], include_groups=False).to_dict())
    names = edr_f.set_index("edrpou")
    buyers = sorted(set(S.buyer))
    bstats = sells[sells.buyer.isin(buyers)].groupby("buyer").agg(lots=("buyer_lots", "first"), suppliers=("edrpou", "nunique"),
                                                                  top_share=("share_won", "max")).reset_index()
    breg = c.execute(f"SELECT buyer_edrpou AS buyer, mode(buyer_region) AS region FROM {b} GROUP BY 1").df().set_index("buyer").region
    return {"T": T, "label_known": label_known, "firms": F, "pairs": E_c, "ident": E_i, "off": E_o, "sells": S, "patterns": pats,
            "officers": officers, "names": names, "buyers": bstats.assign(region=bstats.buyer.map(breg)), "comms": cs,
            "screened": int(len(firm)), "base_pop": float(firm.loc[~firm.sanctioned_before, "sanctioned_after"].mean()) if label_known else None}


def render(L: dict, named: bool, reg: dict) -> dict:
    names = L["names"]
    nm = lambda e: (names.short_name.get(e) or names.name.get(e)) if e in names.index else None
    pp = {}

    def person_label(p):
        if named:
            return p
        if p not in pp:
            pp[p] = pz(p, "P")
        return pp[p]
    idx = {e: i for i, e in enumerate(L["firms"].edrpou)}
    nodes = []
    for r in L["firms"].itertuples():
        public_name = reg.get(r.edrpou) if (r.sanctioned_before or r.sanctioned_after) else None
        nodes.append({"i": idx[r.edrpou], "k": "s", "id": (r.edrpou if named else pz(r.edrpou, "S")),
                      "name": (nm(r.edrpou) if named else public_name), "gbm": r.gbm, "cn": r.cn, "gnn": r.gnn,
                      "bids": int(r.bids), "wins": int(r.wins), "wr": round(float(r.win_rate), 3), "lw": round(float(r.log_won), 2),
                      "cpv": r.cpv, "reg": r.region, "nb": int(r.n_buyers), "first": str(r.first)[:10], "last": str(r.last)[:10],
                      "sb": bool(r.sanctioned_before), "sa": bool(r.sanctioned_after), "fp": r.first_post, "comm": int(r.comm),
                      "off": [[ro, person_label(p)] for ro, p in L["officers"].get(r.edrpou, [])]})
    bidx = {b: len(nodes) + j for j, b in enumerate(L["buyers"].buyer)}
    for r in L["buyers"].itertuples():
        nodes.append({"i": bidx[r.buyer], "k": "b", "id": (r.buyer if named else pz(r.buyer, "B")),
                      "name": (nm(r.buyer) if named else None), "lots": int(r.lots), "sup": int(r.suppliers),
                      "top": round(float(r.top_share), 3), "reg": r.region})
    edges = []
    for r in L["pairs"].itertuples():
        edges.append({"s": idx[r.a], "t": idx[r.b], "e": "c", "n": int(r.lots), "aw": int(r.a_wins), "bw": int(r.b_wins), "nw": int(r.none_won),
                      "gap": None if pd.isna(r.gap) else round(float(r.gap), 4), "f": str(r.first)[:10], "l": str(r.last)[:10], "nbuy": int(r.buyers),
                      "mb": round(float(r.mean_bidders), 1)})
    for r in L["ident"].itertuples():
        edges.append({"s": idx[r.a], "t": idx[r.b], "e": "i", "kinds": sorted(r.kinds)})
    for r in L["off"].itertuples():
        edges.append({"s": idx[r.a], "t": idx[r.b], "e": "o", "persons": [person_label(p) for p in r.persons], "roles": r.roles})
    for r in L["sells"].itertuples():
        edges.append({"s": idx[r.edrpou], "t": bidx[r.buyer], "e": "b", "n": int(r.lots), "w": int(r.wins), "sh": round(float(r.share_won), 3)})
    pats = {}
    for k, v in L["patterns"].items():
        out = []
        for d in v:
            o = {"m": [idx[m] for m in d["members"]], "score": round(d["score"], 3), "why": d["why"]}
            if "roles" in d:
                o["roles"] = {str(idx[m]): r for m, r in d["roles"].items() if m in idx}
            if "buyer" in d and d["buyer"] in bidx:
                o["buyer"] = bidx[d["buyer"]]
            out.append(o)
        pats[k] = out
    return {"T": L["T"], "label_known": L["label_known"], "named": named, "screened": L["screened"], "base_pop": L["base_pop"], "nodes": nodes, "edges": edges,
            "patterns": pats}


def run() -> None:
    edr_f = pd.read_parquet(EDR / "edr_firms.parquet")
    edr_p = pd.read_parquet(EDR / "edr_people.parquet")
    reg = reg_names("2026-09-21")
    layers = {"backtest": build_layer(TEST, True, edr_f, edr_p), "now": build_layer(NOW, False, edr_f, edr_p)}
    for named in (False, True):
        out = {k: render(L, named, reg) for k, L in layers.items()}
        p = ROOT / "webapp" / ("lab_named.json" if named else "lab_public.json")
        p.write_text(json.dumps(clean(json.loads(json.dumps(out, default=str))), separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        log(f"wrote {p.name} ({p.stat().st_size / 1e6:.1f} MB): " +
            " | ".join(f"{k}: {len(v['nodes'])} nodes, {len(v['edges'])} edges, " +
                       ", ".join(f"{pk} {len(pv)}" for pk, pv in v["patterns"].items()) for k, v in out.items()))
