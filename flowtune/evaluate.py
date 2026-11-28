"""Equal-budget comparison of all methods on held-out designs.

    python -m flowtune.evaluate --budget 120 --seeds 30 --policy results/ppo.npz

Every method gets the same design seeds and the same compute budget, and is
charged through the same Session accounting. Reports median and IQR.
"""
import argparse
import csv
import os

import numpy as np

from .backends import SurrogateBackend
from .baselines import BASELINES
from .env import FlowTuneEnv, N_ACTIONS, OBS_DIM
from .ppo import PPOAgent
from .session import Session


def run_baseline(fn, backend, budget, seed, params=None):
    s = Session(backend, budget, seed)
    fn(s, np.random.default_rng(seed + 7919), **(params or {}))
    return s


def run_policy(agent, backend, budget, seed, greedy=False):
    env = FlowTuneEnv(backend, budget)
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        a, _ = agent.act(obs, info["action_mask"], greedy=greedy)
        obs, _, done, _, info = env.step(a)
    return env.session


def evaluate(methods, make_backend, budget, seeds, grid=None):
    grid = grid if grid is not None else np.linspace(0, budget, 25)
    out = {}
    for name, runner in methods.items():
        finals, curves, stats = [], [], []
        for seed in seeds:
            s = runner(make_backend(), budget, seed)
            finals.append(s.improvement)
            curves.append([s.curve_at(t) for t in grid])
            stats.append((s.n_runs, s.n_finished, s.n_failed))
        out[name] = {"final": np.array(finals), "curve": np.array(curves),
                     "runs": np.mean(stats, axis=0)}
    return out, grid


def summarize(out):
    rows = []
    for name, r in out.items():
        q1, med, q3 = np.percentile(r["final"], [25, 50, 75])
        rows.append({"method": name, "median_improvement": round(float(med), 4),
                     "q1": round(float(q1), 4), "q3": round(float(q3), 4),
                     "mean": round(float(r["final"].mean()), 4),
                     "runs_started": round(float(r["runs"][0]), 1),
                     "runs_finished": round(float(r["runs"][1]), 1),
                     "runs_failed_drc": round(float(r["runs"][2]), 1)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--policy", default=None, help="trained PPO weights (.npz)")
    ap.add_argument("--methods", default="random,threshold_abort,successive_halving,tpe,prior_local_search")
    ap.add_argument("--baseline-params", default=None,
                    help="JSON from tune_baselines.py; untuned defaults if omitted")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    import json
    bp = json.load(open(args.baseline_params)) if args.baseline_params else {}
    methods = {n: (lambda b, bud, sd, f=BASELINES[n], p=bp.get(n): run_baseline(f, b, bud, sd, p))
               for n in args.methods.split(",")}
    if args.policy:
        agent = PPOAgent(OBS_DIM, N_ACTIONS).load(args.policy)
        methods["ppo"] = lambda b, bud, sd: run_policy(agent, b, bud, sd)
    out, grid = evaluate(methods, SurrogateBackend, args.budget, range(args.seeds))
    rows = summarize(out)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for name, r in out.items():
            med = np.median(r["curve"], axis=0)
            lo, hi = np.percentile(r["curve"], [25, 75], axis=0)
            ax.plot(grid, 100 * med, label=name)
            ax.fill_between(grid, 100 * lo, 100 * hi, alpha=0.15)
        ax.set_xlabel("compute used (minutes)")
        ax.set_ylabel("improvement over default flow (%)")
        ax.set_title("Surrogate backend: plumbing check only, not a research result")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "curves.png"), dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
