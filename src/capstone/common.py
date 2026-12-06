"""Paths, config, logging, the temporal split and the run manifest."""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SEED = CFG["seed"]

RAW = ROOT / "data" / "raw"            # Snowflake extracts (read-only, shared with the research study)
LAB = ROOT / "data" / "labels"         # AMCU register (read-only)
INT = ROOT / "data" / "interim"
FEAT = ROOT / "data" / "features"
OUT = ROOT / "outputs"
FIG, TAB, SCO, MOD, LOGS = (OUT / d for d in ("figures", "tables", "scores", "models", "logs"))
for p in (INT, FEAT, FIG, TAB, SCO, MOD, LOGS):
    p.mkdir(parents=True, exist_ok=True)

SPLIT = CFG["split"]
TRAIN, VAL, FINAL, TEST = SPLIT["train"], SPLIT["val"], SPLIT["final_fit"], SPLIT["test"]


def label_end(T: str) -> str:
    if T == TEST:
        return SPLIT["test_label_end"]
    return (pd.Timestamp(T) + pd.DateOffset(years=SPLIT["horizon_years"])).strftime("%Y-%m-%d")


ORIGINS = sorted(set(TRAIN + FINAL + [VAL, TEST]))

# leakage guards: no label used for model selection comes from after the validation origin,
# and no label used for fitting comes from after the test origin
assert all(label_end(T) <= VAL for T in TRAIN), "train labels must close by the validation origin"
assert all(label_end(T) <= TEST for T in FINAL), "final-fit labels must close by the test origin"
assert label_end(VAL) <= TEST


def window_start(T: str) -> str:
    return (pd.Timestamp(T) - pd.DateOffset(years=CFG["population"]["lookback_years"])).strftime("%Y-%m-%d")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(stage: str, **info) -> None:
    rec = {"stage": stage, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0], **info}
    with open(LOGS / "manifest.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")


METRICS = OUT / "metrics.json"


def update_metrics(section: str, payload) -> None:
    data = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    data[section] = payload
    METRICS.write_text(json.dumps(data, indent=1, default=str, ensure_ascii=False))


def save_part(section: str, key: str, payload) -> None:
    """Per-model result file (safe when several training queues run at once); merged by read_part."""
    d = OUT / section
    d.mkdir(exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps(payload, indent=1, default=str))


def read_part(section: str) -> dict:
    d = OUT / section
    return {f.stem: json.loads(f.read_text()) for f in sorted(d.glob("*.json"))} if d.exists() else {}


def read_metrics() -> dict:
    return json.loads(METRICS.read_text()) if METRICS.exists() else {}


def duck(mem: str = "8GB"):
    import duckdb
    c = duckdb.connect()
    tmp = INT / "duckdb_tmp"
    tmp.mkdir(exist_ok=True)
    c.execute(f"SET memory_limit='{mem}'; SET threads={os.cpu_count()}; SET preserve_insertion_order=false; "
              f"SET temp_directory='{tmp}'")
    return c
