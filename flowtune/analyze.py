"""Go/no-go analysis of a run log (see collect.py).

    python -m flowtune.analyze logs/ibex_sky130hd.jsonl

The project's premise holds only if, on the real flow,
  (1) the late stages (routing) carry most of the compute cost, and
  (2) what is visible before routing predicts the final result
      (final cost and/or failure).
This prints both, so the premise can be rejected early.
"""
import json
import sys

import numpy as np

from .costs import proxy_cost
from .knobs import STAGES


def load(path):
    ref, runs = None, []
    for line in open(path):
        d = json.loads(line)
        if "ref" in d and "stages" not in d:
            ref = d["ref"]
        else:
            runs.append(d)
    return ref, runs


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def analyze(ref, runs):
    out = {"runs": len(runs), "completed": sum(r["completed"] for r in runs)}
    out["failed_at"] = {}
    for r in runs:
        if not r["completed"]:
            s = r["stages"][-1]["stage"]
            out["failed_at"][s] = out["failed_at"].get(s, 0) + 1
    mins = {s: [] for s in STAGES}
    for r in runs:
        for st in r["stages"]:
            mins[st["stage"]].append(st["minutes"])
    mean = {s: float(np.mean(v)) if v else 0.0 for s, v in mins.items()}
    total = sum(mean.values()) or 1.0
    out["stage_minutes"] = {s: round(m, 3) for s, m in mean.items()}
    out["stage_share"] = {s: round(m / total, 3) for s, m in mean.items()}
    out["stage_cv"] = {s: round(float(np.std(v) / np.mean(v)), 3) if len(v) > 1 and np.mean(v) > 0
                       else None for s, v in mins.items()}
    full = [r["minutes"] for r in runs if r["completed"]]
    out["full_run_minutes"] = {"mean": round(float(np.mean(full)), 2),
                               "min": round(float(np.min(full)), 2),
                               "max": round(float(np.max(full)), 2)} if full else None
    done = [r for r in runs if r["completed"] and r.get("cost") is not None]
    out["cost"] = ({"n": len(done), "best": round(min(r["cost"] for r in done), 4),
                    "median": round(float(np.median([r["cost"] for r in done])), 4),
                    "worst": round(max(r["cost"] for r in done), 4)} if done else None)
    # how well does the proxy after each stage rank the final cost?
    out["proxy_vs_final_spearman"] = {}
    if ref and len(done) >= 3:
        for i, stage in enumerate(STAGES[:-1]):
            px = []
            for r in done:
                m = {}
                for st in r["stages"][: i + 1]:
                    m.update(st["metrics"])
                px.append(proxy_cost(m, ref))
            v = spearman(px, [r["cost"] for r in done])
            out["proxy_vs_final_spearman"][stage] = None if v != v else round(v, 3)
    # cost that an oracle abort before routing would have saved on failed runs
    pre = sum(mean[s] for s in STAGES[: STAGES.index("route")])
    out["share_of_cost_before_route"] = round(pre / total, 3)
    return out


def main():
    ref, runs = load(sys.argv[1])
    out = analyze(ref, runs)
    print(json.dumps(out, indent=1))
    late = out["stage_share"]["route"] + out["stage_share"]["finish"]
    print(f"\nRouting+finish share of compute: {100 * late:.0f}%  "
          f"({'supports' if late >= 0.5 else 'does NOT support'} premise 1 at >=50%)")
    sp = out["proxy_vs_final_spearman"]
    if sp:
        best = max((v for k, v in sp.items() if v is not None and k != "route"), default=float("nan"))
        print(f"Best pre-route proxy rank correlation with final cost: {best:.2f}  "
              f"({'supports' if best >= 0.5 else 'does NOT support'} premise 2 at >=0.5)")


if __name__ == "__main__":
    main()
