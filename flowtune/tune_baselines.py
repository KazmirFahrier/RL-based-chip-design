"""Give every baseline the same tuning care: grid-search its hyperparameters
on tuning designs (seeds disjoint from training and evaluation designs) and
save the winners for evaluate.py.

    python -m flowtune.tune_baselines --seeds 40 --out results/baseline_params.json
"""
import argparse
import json
import os
from itertools import product

import numpy as np

from .backends import SurrogateBackend
from .baselines import BASELINES
from .session import Session

GRIDS = {
    "random": [{}],
    "threshold_abort": [{"congestion_limit": c} for c in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2)],
    "successive_halving": [{"n": n, "eta": e} for n, e in ((4, 2), (8, 2), (6, 3), (9, 3), (16, 4))],
    "tpe": [{"gamma": g, "prune": p, "n_startup": s}
            for g, p, s in product((0.15, 0.25, 0.35), (True, False), (4, 8))],
}
TUNE_SEED0 = 2_000_000


def score(fn, params, budget, seeds, make_backend=SurrogateBackend):
    vals = []
    for seed in seeds:
        s = Session(make_backend(), budget, seed)
        fn(s, np.random.default_rng(seed + 7919), **params)
        vals.append(s.improvement)
    return float(np.mean(vals))


def find_prior_config(seeds, n_configs=300, fail_cost=1.5, make_backend=SurrogateBackend):
    """Static configuration with the best mean single-run cost on prior designs."""
    from .baselines import _finish, _flat, _full_random, _plan
    rng = np.random.default_rng(0)
    best, best_cost = None, np.inf
    for _ in range(n_configs):
        flat, costs = _flat(_full_random(rng)), []
        for seed in seeds:
            s = Session(make_backend(), 1e9, seed)
            run = s.new_run()
            _finish(s, run, _plan(flat))
            costs.append(run.cost / s.ref_cost if run.cost is not None else fail_cost)
        if np.mean(costs) < best_cost:
            best, best_cost = flat, float(np.mean(costs))
    return best, best_cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--out", default="results/baseline_params.json")
    a = ap.parse_args()
    seeds = range(TUNE_SEED0, TUNE_SEED0 + a.seeds)
    best = {}
    for name, grid in GRIDS.items():
        scored = [(score(BASELINES[name], p, a.budget, seeds), p) for p in grid]
        s, p = max(scored, key=lambda t: t[0])
        best[name] = p
        print(f"{name:20s} best mean {s:.4f} with {p}  (tried {len(grid)})", flush=True)
    flat, c = find_prior_config(list(seeds)[:20])
    best["prior_local_search"] = {"flat": flat}
    print(f"prior_local_search   static config with mean single-run cost {c:.4f}: {flat}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(best, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
