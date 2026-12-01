"""Summarise real-flow sessions written by flowtune/realrun.py.

    python3 -m flowtune.realsummary 'logs/real_*.jsonl'
"""
import glob
import json
import sys

import numpy as np


def load(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        last = None
        for line in open(p):
            d = json.loads(line)
            if d.get("summary"):
                last = d
        if last:
            out.append(last)
    return out


def main():
    sessions = load(sys.argv[1] if len(sys.argv) > 1 else "logs/real_*.jsonl")
    table = {}
    for s in sessions:
        table.setdefault(s["design"], {}).setdefault(s["method"], []).append(s)
    for design, methods in sorted(table.items()):
        print(f"== {design}  (default cost {next(iter(methods.values()))[0]['ref_cost']:.3f})")
        for method, ss in sorted(methods.items(), key=lambda kv: -np.mean([x["improvement"] for x in kv[1]])):
            imp = [x["improvement"] for x in ss]
            print(f"  {method:20s} n={len(ss)}  improvement mean {100 * np.mean(imp):5.1f}%  "
                  f"per seed {[round(100 * v, 1) for v in imp]}  best cost {min(x['best_cost'] for x in ss):.3f}  "
                  f"runs started/finished {np.mean([x['runs_started'] for x in ss]):.1f}/"
                  f"{np.mean([x['runs_finished'] for x in ss]):.1f}")


if __name__ == "__main__":
    main()
