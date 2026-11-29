"""Does what was learned on one design carry over to another?

    python3 -m flowtune.compare ibex='logs/ibex_ice_*.jsonl' aes='logs/ice_aes_*.jsonl' \
        jpeg='logs/ice_jpeg_*.jsonl' riscv32i='logs/ice_riscv32i_*.jsonl' ibex7='logs/ice_ibex7_*.jsonl'

(quote the patterns; they are expanded here). For every design it prints the
finish rate by routability setting and by utilization relative to the design's
own default, and how well global-route detour predicts failure. Then, for
every ordered pair, it applies two things learned on the source design to the
target design:

  * the static "safe region": the (routability, utilization-offset) cells
    where at least 75% of the source's runs finished
  * the detour abort threshold: the largest detour among the source's
    finished runs (so it would have aborted none of them)

If both transfer cleanly everywhere, static rules are enough and an adaptive
policy has little to add in this knob space.
"""
import glob
import json
import sys

import numpy as np

from .analyze import _before_route, auc, load
from .costs import ppa_cost


def _cell(r):
    k = r["knobs"]
    return (k.get("GPL_ROUTABILITY_DRIVEN", 1), k.get("CORE_UTILIZATION", 50) - 50)


def _num(v, nd=3):
    return None if v != v else round(v, nd)


def _rate(rs):
    return f"{sum(r['completed'] for r in rs)}/{len(rs)}" if rs else "-"


def summarize(ref, runs):
    ref_cost = ppa_cost({**ref, "drc": 0}, ref) if ref else None
    done = [r for r in runs if r["completed"] and r.get("cost") is not None]
    with_detour = [r for r in runs if "detour" in _before_route(r)]
    on = [r for r in with_detour if _cell(r)[0] == 1]
    out = {
        "runs": len(runs), "finished": len(done),
        "default_cost": None if ref_cost is None else round(ref_cost, 3),
        "default_minutes": None if not ref else ref.get("default_minutes"),
        "best_cost": round(min(r["cost"] for r in done), 3) if done else None,
        "better_than_default": sum(r["cost"] < ref_cost - 1e-9 for r in done) if ref_cost else None,
        "finished_routability_off": _rate([r for r in runs if _cell(r)[0] == 0]),
        "finished_routability_on": _rate([r for r in runs if _cell(r)[0] == 1]),
        "finished_by_util_offset_routability_on": {
            off: _rate([r for r in runs if _cell(r) == (1, off)])
            for off in sorted({_cell(r)[1] for r in runs})},
        "detour_auc_all": _num(auc([_before_route(r)["detour"] for r in with_detour],
                                   [not r["completed"] for r in with_detour])),
        "detour_auc_routability_on": _num(auc([_before_route(r)["detour"] for r in on],
                                              [not r["completed"] for r in on])),
    }
    cells = {}
    for r in runs:
        cells.setdefault(_cell(r), []).append(r["completed"])
    out["_safe"] = {c for c, v in cells.items() if len(v) >= 3 and np.mean(v) >= 0.75}
    fin = [_before_route(r).get("detour") for r in done]
    fin = [d for d in fin if d is not None]
    out["_threshold"] = max(fin) if fin else None
    out["_ref_cost"] = ref_cost
    return out


def transfer(src, tgt_runs, tgt_ref_cost):
    inside = [r for r in tgt_runs if _cell(r) in src["_safe"]]
    outside = [r for r in tgt_runs if _cell(r) not in src["_safe"]]
    out = {"safe_region_finished_inside": _rate(inside),
           "safe_region_finished_outside": _rate(outside)}
    t = src["_threshold"]
    rows = [r for r in tgt_runs if "detour" in _before_route(r)
            and any(s["stage"] == "route" for s in r["stages"])]
    if t is not None and rows:
        cut = [r for r in rows if _before_route(r)["detour"] > t]
        late = lambda r: sum(s["minutes"] for s in r["stages"] if s["stage"] in ("route", "finish"))
        out.update({
            "threshold": round(t, 3), "aborted": len(cut),
            "aborted_that_would_fail": sum(not r["completed"] for r in cut),
            "compute_saved_share": round(sum(late(r) for r in cut) / max(1e-9, sum(r["minutes"] for r in rows)), 3),
            "better_than_default_lost": sum(1 for r in cut if r["completed"] and r.get("cost") is not None
                                            and tgt_ref_cost and r["cost"] < tgt_ref_cost - 1e-9),
            "failures_not_caught": sum(not r["completed"] for r in rows) - sum(not r["completed"] for r in cut),
        })
    return out


def main(argv=None):
    data = {}
    for arg in (argv or sys.argv[1:]):
        name, pattern = arg.split("=", 1)
        paths = sorted(glob.glob(pattern))
        if not paths:
            print(f"{name}: no files match {pattern}")
            continue
        ref, runs = load(*paths)
        data[name] = (ref, runs, summarize(ref, runs))
    for name, (_, _, s) in data.items():
        print(f"== {name}")
        print(json.dumps({k: v for k, v in s.items() if not k.startswith("_")}, indent=1))
    names = list(data)
    for a in names:
        for b in names:
            if a != b:
                print(f"== learned on {a}, applied to {b}")
                print(json.dumps(transfer(data[a][2], data[b][1], data[b][2]["_ref_cost"]), indent=1))


if __name__ == "__main__":
    main()
