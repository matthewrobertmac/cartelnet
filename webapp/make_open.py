"""Build the published ("open") Network Lab file from the named and pseudonymised lab layers.

Shown openly: company and buyer names and their EDRPOU codes (public Unified State Register data).
Still masked: sole traders (their trading name is a private person's name and their code is a personal tax
number) and the personal names of registered officers (heads, founders, beneficiaries, signers), which keep
their stable pseudonyms (P-xxxxxx) so shared-officer links remain visible.

Run after `python -m capstone lab`:  python3 webapp/make_open.py   (overwrites webapp/lab_public.json)
"""
import json
import re
from pathlib import Path

here = Path(__file__).parent
named = json.loads((here / "lab_named.json").read_text())
pseudo = json.loads((here / "lab_pseudo.json").read_text()) if (here / "lab_pseudo.json").exists() else json.loads((here / "lab_public.json").read_text())
(here / "lab_pseudo.json").write_text(json.dumps(pseudo, ensure_ascii=False, separators=(",", ":")))  # keep the pseudonymised source

out = {}
for k, L in named.items():
    P = pseudo[k]
    assert len(L["nodes"]) == len(P["nodes"]) and len(L["edges"]) == len(P["edges"])
    nodes = []
    for a, b in zip(L["nodes"], P["nodes"]):
        assert a["i"] == b["i"] and a["k"] == b["k"]
        n = dict(a)
        company = a["k"] == "b" or re.fullmatch(r"\d{8}", a["id"] or "")
        if not company:                      # sole trader: keep the pseudonym (and any AMCU-register name)
            n["id"], n["name"] = b["id"], b.get("name")
        n["off"] = b.get("off")              # officer names stay pseudonymised
        nodes.append(n)
    edges = [dict(a, persons=b["persons"]) if a["e"] == "o" else a for a, b in zip(L["edges"], P["edges"])]
    out[k] = {**L, "nodes": nodes, "edges": edges, "named": "companies"}

(here / "lab_public.json").write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
print("lab_public.json", round((here / "lab_public.json").stat().st_size / 1e6, 1), "MB (company names open; officers and sole traders pseudonymised)")
