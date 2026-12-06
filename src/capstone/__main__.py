"""python -m capstone <stage> [args]   e.g.  python -m capstone tune mlp seq   |   python -m capstone build eda"""
import importlib
import sys
import time

from .common import log, manifest

STAGES = ["build", "eda", "baselines", "tune", "final", "evaluate", "explain", "figures"]
TAKES_ARGS = {"tune", "final", "explain"}

if __name__ == "__main__":
    argv = sys.argv[1:] or STAGES
    if argv[0] in TAKES_ARGS:
        jobs = [(argv[0], argv[1:] or None)]
    else:
        jobs = [(s, None) for s in argv]
    for stage, args in jobs:
        t = time.time()
        log(f"=== stage {stage} {args or ''} ===")
        mod = importlib.import_module(f"capstone.{stage}")
        mod.run(args) if args else mod.run()
        manifest(stage, event="done", args=args, seconds=round(time.time() - t, 1))
        log(f"=== {stage} done in {time.time() - t:.0f}s ===")
