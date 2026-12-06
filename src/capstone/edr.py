"""
Stage `edr`: company names and registered officers from Ukraine's Unified State Register (EDR, legal entities),
snapshot 2026-09-27, copied from the project's own GCS archive (gs://prozorro-api-archive-zorro-493007/external/edr/).

Streams the 3.2 GB windows-1251 XML once and keeps only codes that appear in our bids (suppliers and buyers).
Outputs (data/edr/, local only, git-ignored):
  edr_firms.parquet   edrpou, name, short_name, opf, status, reg_date
  edr_people.parquet  edrpou, role (founder | beneficiary | head | signer), person (normalised upper-case name)
Persons are public-register entries; they are used only in the LOCAL named explorer, never in published outputs.
"""
from __future__ import annotations

import re
import subprocess

import pandas as pd
from lxml import etree

from .common import INT, ROOT, duck, log

EDR = ROOT / "data" / "edr"
ZIP = EDR / "00_UO.zip"
RE_ROLE = re.compile(r"\s+-\s+(керівник|підписант|.*)$", re.I)


def person(txt: str) -> str:
    s = (txt or "").split(";")[0]
    s = re.sub(r"\s+-\s+[^-]*$", "", s).strip(" .,")
    return re.sub(r"\s+", " ", s).upper()


def run() -> None:
    c = duck()
    codes = set(c.execute(f"""SELECT DISTINCT edrpou FROM read_parquet('{INT / 'bids.parquet'}') WHERE length(edrpou) = 8
                              UNION SELECT DISTINCT buyer_edrpou FROM read_parquet('{INT / 'bids.parquet'}')
                              WHERE length(buyer_edrpou) = 8""").df().iloc[:, 0])
    log(f"edr: keeping {len(codes):,} codes")
    proc = subprocess.Popen(["unzip", "-p", str(ZIP)], stdout=subprocess.PIPE)
    firms, people, n = [], [], 0
    for _, el in etree.iterparse(proc.stdout, tag="SUBJECT", encoding="windows-1251", recover=True, huge_tree=True):
        n += 1
        code = (el.findtext("EDRPOU") or "").strip()
        if code in codes:
            reg = (el.findtext("REGISTRATION") or "").split(";")[0].strip()
            firms.append((code, el.findtext("NAME"), el.findtext("SHORT_NAME"), el.findtext("OPF"), el.findtext("STAN"), reg))
            for tag, role in (("FOUNDERS/FOUNDER", "founder"), ("BENEFICIARIES/BENEFICIARY", "beneficiary")):
                for f in el.iterfind(tag):
                    if f.text:
                        people.append((code, role, person(f.text)))
            for s in el.iterfind("SIGNERS/SIGNER"):
                if s.text:
                    role = "head" if "керівник" in s.text.lower() else "signer"
                    people.append((code, role, person(s.text)))
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]
        if n % 500_000 == 0:
            log(f"  {n:,} records scanned, {len(firms):,} kept")
    proc.wait()
    f = pd.DataFrame(firms, columns=["edrpou", "name", "short_name", "opf", "status", "reg_date"])
    # a code can appear more than once (re-registrations): keep the registered / most recent record
    f["active"] = f.status.fillna("").str.contains("зареєстр")
    f = f.sort_values(["edrpou", "active"]).drop_duplicates("edrpou", keep="last").drop(columns="active")
    p = pd.DataFrame(people, columns=["edrpou", "role", "person"]).drop_duplicates()
    p = p[p.person.str.len() > 3]
    f.to_parquet(EDR / "edr_firms.parquet", index=False)
    p.to_parquet(EDR / "edr_people.parquet", index=False)
    log(f"edr: {n:,} records; {len(f):,} firms named; {len(p):,} person-roles; {p.person.nunique():,} distinct persons")
