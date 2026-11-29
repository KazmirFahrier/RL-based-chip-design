"""Log flow runs to a JSONL file (one line per run, appended, resumable).

    # surrogate, 200 random-knob runs
    python -m flowtune.collect --backend surrogate --n 200 --out logs/surrogate.jsonl

    # real flow (see scripts/orfs_make.sh)
    python -m flowtune.collect --backend orfs --platform sky130hd --design ibex \
        --clock-period 10.0 --work-dir orfs_work --n 20 --out logs/ibex_sky130hd.jsonl

The log is the raw material for everything else: the cost-structure check,
fitting the surrogate, and offline RL.
"""
import argparse
import json
import os
import time

import numpy as np

from .costs import ppa_cost
from .knobs import STAGES, random_config


def one_run(backend, ref, rng, policy="random", stop_after=None):
    state, knobs, merged = backend.start(), {}, {}
    rec = {"policy": policy, "stages": [], "completed": False, "t": time.time()}
    for stage in STAGES:
        cfg = backend.default_knobs(stage) if policy == "default" else random_config(stage, rng)
        knobs.update(cfg)
        state, res = backend.run_stage(state, stage, knobs)
        merged.update(res.metrics)
        rec["stages"].append({"stage": stage, "minutes": res.minutes, "ok": res.ok,
                              "metrics": res.metrics})
        if not res.ok or stage == stop_after:
            break
    else:
        rec["completed"] = True
    rec["knobs"] = knobs
    rec["minutes"] = sum(s["minutes"] for s in rec["stages"])
    rec["cost"] = ppa_cost(merged, ref) if rec["completed"] and ref else None
    return rec


def make_backend(a):
    if a.backend == "surrogate":
        from .backends import SurrogateBackend
        return SurrogateBackend()
    from .backends.orfs import ORFSBackend
    ref = json.load(open(a.reference)) if a.reference and os.path.exists(a.reference) else None
    return ORFSBackend(work_dir=a.work_dir, platform=a.platform, design=a.design,
                       clock_period=a.clock_period, make_cmd=a.make_cmd.split(),
                       reference=ref, design_config=a.design_config, threads=a.threads,
                       timeout_minutes=a.timeout_minutes, set_clock=a.set_clock,
                       util_base=a.util_base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["surrogate", "orfs"], default="surrogate")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--policy", choices=["random", "default"], default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--platform", default="sky130hd")
    ap.add_argument("--design", default="gcd")
    ap.add_argument("--design-config", default=None)
    ap.add_argument("--clock-period", type=float, default=None)
    ap.add_argument("--work-dir", default="orfs_work")
    ap.add_argument("--make-cmd", default="scripts/orfs_make.sh")
    ap.add_argument("--threads", type=int, default=None, help="NUM_CORES per flow run")
    ap.add_argument("--timeout-minutes", type=float, default=180.0,
                    help="a stage running longer than this is killed and counts as failed")
    ap.add_argument("--timeout-factor", type=float, default=None,
                    help="after the reference run, limit each stage to this multiple of the "
                         "default flow's total minutes (at least 10 minutes)")
    ap.add_argument("--set-clock", action="store_true",
                    help="force the design's SDC clock period to --clock-period")
    ap.add_argument("--util-base", type=int, default=None,
                    help="the design's own CORE_UTILIZATION; utilization knob values are "
                         "offsets around it (knob 50 = this value)")
    ap.add_argument("--reference", default=None,
                    help="JSON file caching the default-flow result (created if missing)")
    a = ap.parse_args()

    backend = make_backend(a)
    first = None
    if a.backend == "orfs" and backend.reference is None:
        # one default run doubles as the reference and as the first log entry
        first = one_run(backend, None, np.random.default_rng(0), "default")
        if not first["completed"]:
            raise SystemExit("default flow failed:\n" + backend.last_output)
        m = {}
        for st in first["stages"]:
            m.update(st["metrics"])
        backend.reference = {"area": m["area"], "power": m["power"], "wns": m["wns"],
                             "cell_area": m["cell_area"], "clock_period": a.clock_period,
                             "default_minutes": first["minutes"]}
        first["cost"] = ppa_cost(m, backend.reference)
    ref = backend.open(a.seed)
    if a.backend == "orfs" and a.timeout_factor and ref.get("default_minutes"):
        backend.timeout = 60.0 * max(10.0, a.timeout_factor * ref["default_minutes"])
        print(f"stage limit: {backend.timeout / 60:.1f} min", flush=True)
    if a.reference and not os.path.exists(a.reference):
        os.makedirs(os.path.dirname(a.reference) or ".", exist_ok=True)
        json.dump(ref, open(a.reference, "w"), indent=1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    rng = np.random.default_rng(a.seed + done)
    with open(a.out, "a") as f:
        if done == 0:
            f.write(json.dumps({"ref": ref, "backend": a.backend, "platform": a.platform,
                                "design": a.design, "util_base": a.util_base,
                                "set_clock": a.set_clock}) + "\n")
        if first is not None:
            f.write(json.dumps(first) + "\n")
            f.flush()
            print(f"default run: {first['minutes']:.1f} min, cost {first['cost']:.3f}", flush=True)
        for i in range(a.n):
            rec = one_run(backend, ref, rng, a.policy)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"run {i + 1}/{a.n}: {rec['minutes']:.1f} min, "
                  f"{'cost %.3f' % rec['cost'] if rec['cost'] is not None else 'no result'}",
                  flush=True)


if __name__ == "__main__":
    main()
