"""Go/no-go analysis of a run log (see collect.py).

    python -m flowtune.analyze logs/ibex_sky130hd.jsonl
    python -m flowtune.analyze logs/ibex_ice_*.jsonl      # several logs at once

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


def load(*paths):
    """Read one or more run logs; the first reference found is used."""
    ref, runs = None, []
    for path in paths:
        for line in open(path):
            d = json.loads(line)
            if "ref" in d and "stages" not in d:
                ref = ref or d["ref"]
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


def auc(scores, labels):
    """Probability that a random positive has a higher score than a random
    negative (ties count half). labels: 1 = positive."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _before_route(r):
    m = {}
    for st in r["stages"]:
        if st["stage"] == "route":
            break
        m.update(st["metrics"])
    return m


def abort_analysis(ref, runs, signal="detour"):
    """What a single-threshold abort rule on a pre-route signal would have
    done on this log: compute saved vs good runs thrown away."""
    ref_cost = None
    if ref:
        from .costs import ppa_cost
        ref_cost = ppa_cost({**ref, "drc": 0}, ref)
    rows = []
    for r in runs:
        m = _before_route(r)
        st = {x["stage"]: x for x in r["stages"]}
        if signal not in m or "route" not in st:
            continue
        late = st["route"]["minutes"] + st.get("finish", {"minutes": 0.0})["minutes"]
        rows.append({"x": m[signal], "late": late, "total": r["minutes"],
                     "done": bool(r["completed"]), "cost": r.get("cost"),
                     "route": st["route"]["minutes"]})
    if len(rows) < 5:
        return None
    x = [r["x"] for r in rows]
    out = {"signal": signal, "n": len(rows), "failed": sum(not r["done"] for r in rows),
           "auc_predicts_failure": round(auc(x, [not r["done"] for r in rows]), 3),
           "spearman_vs_route_minutes": round(spearman(x, [r["route"] for r in rows]), 3),
           "compute_total_min": round(sum(r["total"] for r in rows), 1),
           "compute_on_failed_runs_min": round(sum(r["total"] for r in rows if not r["done"]), 1)}
    done_costs = [r["cost"] for r in rows if r["done"] and r["cost"] is not None]
    best = min(done_costs) if done_costs else None
    table = []
    for q in (50, 60, 70, 80, 90):
        t = float(np.percentile(x, q))
        cut = [r for r in rows if r["x"] > t]
        kept = [r for r in rows if r["x"] <= t]
        kept_costs = [r["cost"] for r in kept if r["done"] and r["cost"] is not None]
        table.append({
            "threshold": round(t, 3), "aborted": len(cut),
            "aborted_that_would_fail": sum(not r["done"] for r in cut),
            "minutes_saved": round(sum(r["late"] for r in cut), 1),
            "saved_share": round(sum(r["late"] for r in cut) / max(1e-9, sum(r["total"] for r in rows)), 3),
            "better_than_default_lost": (sum(1 for r in cut if r["done"] and r["cost"] is not None
                                             and r["cost"] < ref_cost) if ref_cost else None),
            "best_run_kept": bool(kept_costs and best is not None and min(kept_costs) <= best + 1e-12),
        })
    out["threshold_rules"] = table
    return out


def best_runs(ref, runs, k=5):
    done = sorted((r for r in runs if r["completed"] and r.get("cost") is not None),
                  key=lambda r: r["cost"])
    return [{"cost": round(r["cost"], 4), "minutes": round(r["minutes"], 1), "knobs": r["knobs"]}
            for r in done[:k]]


def main():
    ref, runs = load(*sys.argv[1:])
    out = analyze(ref, runs)
    for sig in ("detour", "congestion"):
        out["abort_on_" + sig] = abort_analysis(ref, runs, sig)
    out["best_runs"] = best_runs(ref, runs)
    if ref:
        from .costs import ppa_cost
        out["default_cost"] = round(ppa_cost({**ref, "drc": 0}, ref), 4)
        costs = [r["cost"] for r in runs if r["completed"] and r.get("cost") is not None]
        out["runs_better_than_default"] = sum(c < out["default_cost"] - 1e-9 for c in costs)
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
