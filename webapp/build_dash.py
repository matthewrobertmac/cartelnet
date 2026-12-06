"""Build the compact watchlist files the dashboard reads, from the Network Lab layers and the explorer case replays.

  watch_public.json  pseudonymous (published with the app)
  watch_named.json   company names, registry codes and registered officers (LOCAL ONLY, never published)

Per layer: the TOP_N suppliers by LightGBM risk percentile, each with its activity, outcome, the lab patterns it
belongs to, its strongest co-bidding partners, identity links and main buyers. Placeholder codes ("00000000")
and zero-filled region strings from the raw records are dropped.
"""
import json
import re
from pathlib import Path

here = Path(__file__).parent
TOP_N = 600
PAT_NAMES = {"rotation": "Bid rotation", "cover": "Cover bidding", "phantom": "Phantom bidder", "file_ring": "Identical-file ring",
             "officer": "Shared officer", "contact_ring": "Shared contacts", "capture": "Buyer capture", "next": "Linked to sanctioned firms",
             "community": "High-risk community"}


def bad_id(x):
    return x is None or re.fullmatch(r"0+", str(x)) is not None


def region(r):
    return None if (r is None or re.fullmatch(r"0+", str(r))) else r


def layer(L, named):
    nodes = {n["i"]: n for n in L["nodes"]}
    sup = [n for n in L["nodes"] if n["k"] == "s" and n.get("gbm") is not None and not bad_id(n["id"])]
    sup.sort(key=lambda n: -n["gbm"])
    keep = {n["i"] for n in sup[:TOP_N]}
    pats = {}
    for p, insts in L["patterns"].items():
        for inst in insts:
            for m in inst["m"]:
                if m in keep:
                    role = (inst.get("roles") or {}).get(str(m))
                    pats.setdefault(m, []).append({"p": p, "role": role, "why": inst["why"], "size": len(inst["m"])})
    cob, ident, off, buy = {}, {}, {}, {}
    for e in L["edges"]:
        for a, b in ((e["s"], e["t"]), (e["t"], e["s"])):
            if a not in keep or bad_id(nodes[b].get("id")):
                continue
            if e["e"] == "c":
                me, them = (e["aw"], e["bw"]) if a == e["s"] else (e["bw"], e["aw"])
                cob.setdefault(a, []).append([b, e["n"], me, them])
            elif e["e"] == "i":
                ident.setdefault(a, []).append([b, e["kinds"]])
            elif e["e"] == "o":
                off.setdefault(a, []).append([b, e["persons"]])
            elif e["e"] == "b" and a == e["s"]:
                buy.setdefault(a, []).append([b, e["n"], e["w"]])

    def ref(i):
        n = nodes[i]
        return {"name": n.get("name") or n["id"], "id": n["id"], "gbm": None if n.get("gbm") is None else round(n["gbm"], 4), "k": n["k"],
                "sb": n.get("sb"), "sa": n.get("sa"), "reg": region(n.get("reg"))}

    out = []
    for rank, n in enumerate(sup[:TOP_N], 1):
        i = n["i"]
        cb = sorted(cob.get(i, []), key=lambda r: -r[1])[:8]
        out.append({
            "rank": rank, "name": n.get("name") or n["id"], "id": n["id"],
            "gbm": round(n["gbm"], 5), "cn": None if n.get("cn") is None else round(n["cn"], 5),
            "bids": n["bids"], "wins": n["wins"], "wr": n["wr"], "cpv": n["cpv"], "reg": region(n.get("reg")),
            "first": (n.get("first") or "")[:10] or None, "last": (n.get("last") or "")[:10] or None,
            "sa": n.get("sa"), "fp": n.get("fp"),
            "off": n.get("off") or [],
            "pats": pats.get(i, []),
            "cob": [{**ref(b), "lots": lots, "me": me, "them": them} for b, lots, me, them in cb],
            "ident": [{**ref(b), "kinds": k} for b, k in ident.get(i, [])[:8]],
            "offlinks": [{**ref(b), "persons": p} for b, p in off.get(i, [])[:8]],
            "buyers": [{"name": nodes[b].get("name") or nodes[b]["id"], "reg": region(nodes[b].get("reg")), "lots": nl, "won": w}
                       for b, nl, w in sorted(buy.get(i, []), key=lambda r: -r[1])[:5] if not bad_id(nodes[b].get("id"))],
        })
    counts = {p: len(v) for p, v in L["patterns"].items()}
    return {"T": L["T"], "label_known": L["label_known"], "screened": L["screened"], "base_pop": L.get("base_pop"),
            "firms": out, "pattern_counts": counts}


def build(src, dst, named):
    lab = json.loads((here / src).read_text())
    ex = json.loads((here / ("explorer_named.json" if named else "explorer_public.json")).read_text())
    out = {"named": named, "pattern_names": PAT_NAMES, "layers": {k: layer(v, named) for k, v in lab.items()}, "cases": ex["cases"]}
    (here / dst).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    print(dst, round((here / dst).stat().st_size / 1e6, 2), "MB")


build("lab_public.json", "watch_public.json", False)
build("lab_named.json", "watch_named.json", True)
