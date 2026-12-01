"""Leave-one-design-out comparison on simulators fitted to real runs.

    python3 -m flowtune.lodo --models models/ibex.json models/riscv32i.json models/aes.json models/jpeg.json

For each design D in turn: everything that can be learned beforehand (the
agent's policy, every baseline's hyperparameters, the transfer baselines'
static configuration) is learned on the OTHER designs, with randomised
perturbations. Then every method gets the same compute budget on D, a design
none of them has seen: `--budget-factor` times D's default run time.

Methods
  random, successive_halving, tpe      adaptive, no prior knowledge of knobs
  threshold_abort                      random + design-normalised detour abort rule
  prior_local_search                   transfer: prior static config + hill climbing
  prior_abort_local                    transfer + abort rule (strongest hand-built opponent)
  ppo                                  the agent, trained on the other designs
  oracle_prior (reference only)        prior_abort_local started from D's own best
                                       static config, which no real method could know
"""
import argparse
import json
import os

import numpy as np

from .backends.fitted import FittedBackend, load_models
from .baselines import BASELINES, _finish, _flat, _full_random, _plan
from .env import N_ACTIONS, OBS_DIM, FlowTuneEnv
from .ppo import PPOAgent
from .session import Session

GRIDS = {
    "random": [{}],
    "threshold_abort": [{"detour_limit": c} for c in (1.02, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5)],
    "successive_halving": [{"n": n, "eta": e} for n, e in ((4, 2), (8, 2), (6, 3), (9, 3), (16, 4))],
    "tpe": [{"gamma": g, "prune": p, "n_startup": s}
            for g in (0.15, 0.25, 0.35) for p in (True, False) for s in (3, 6)],
}
ABORT_LIMITS = (1.05, 1.1, 1.15, 1.2, 1.3, 1.5)


def best_static(models, seeds, n_configs=300, fail_cost=2.5, randomize=True):
    """Static configuration with the best mean single-run cost over designs."""
    rng = np.random.default_rng(0)
    best, best_cost = None, np.inf
    for _ in range(n_configs):
        flat, costs = _flat(_full_random(rng)), []
        for seed in seeds:
            s = Session(FittedBackend(models, randomize=randomize), 1e9, seed)
            run = s.new_run()
            _finish(s, run, _plan(flat))
            costs.append(run.cost / s.ref_cost if run.cost is not None else fail_cost)
        if np.mean(costs) < best_cost:
            best, best_cost = flat, float(np.mean(costs))
    return best, best_cost


def run_baseline(name, params, models, factor, seed, randomize):
    s = Session(FittedBackend(models, randomize=randomize), 0.0, seed, budget_factor=factor)
    BASELINES[name](s, np.random.default_rng(seed + 7919), **params)
    return s


def run_agent(agent, models, factor, seed):
    env = FlowTuneEnv(FittedBackend(models, randomize=False), budget_factor=factor)
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        a, _ = agent.act(obs, info["action_mask"])
        obs, _, done, _, info = env.step(a)
    return env.session


def tune(train_models, factor, seeds):
    mean = lambda name, p: float(np.mean([run_baseline(name, p, train_models, factor, s, True).improvement
                                          for s in seeds]))
    params = {}
    for name, grid in GRIDS.items():
        params[name] = max(grid, key=lambda p: mean(name, p))
    flat, _ = best_static(train_models, list(seeds)[:24])
    params["prior_local_search"] = {"flat": flat}
    params["prior_abort_local"] = max(({"flat": flat, "detour_limit": c} for c in ABORT_LIMITS),
                                      key=lambda p: mean("prior_abort_local", p))
    return params


def train_agent(train_models, factor, iters, sessions, seed):
    env = FlowTuneEnv(FittedBackend(train_models, randomize=True), budget_factor=factor)
    agent = PPOAgent(OBS_DIM, N_ACTIONS, seed=seed)
    nxt, log = 1_000_000 + 100_000 * seed, []
    for _ in range(iters):
        trajs, scores = [], []
        for _ in range(sessions):
            t, sc = agent.collect(env, nxt)
            nxt += 1
            trajs.append(t), scores.append(sc)
        agent.update(trajs)
        log.append(float(np.mean(scores)))
    return agent, log


def _stats(v):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"median": round(float(med), 4), "q1": round(float(q1), 4), "q3": round(float(q3), 4),
            "mean": round(float(np.mean(v)), 4)}


def _paired(a, b, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boot = [np.mean(rng.choice(d, len(d))) for _ in range(4000)]
    return {"mean_diff": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
            "wins": round(float((d > 0).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--budget-factor", type=float, default=8.0)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--tune-seeds", type=int, default=40)
    ap.add_argument("--eval-seeds", type=int, default=200)
    ap.add_argument("--agent-seeds", type=int, default=1, help="independent training runs of the agent")
    ap.add_argument("--only", nargs="*", default=None, help="hold out only these designs")
    ap.add_argument("--out", default="results/lodo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    models = load_models(a.models)
    grid = np.linspace(0, 1, 21)
    report, curves = {}, {}
    for held in models:
        name = held["name"]
        if a.only and name not in a.only:
            continue
        train = [m for m in models if m is not held]
        params = tune(train, a.budget_factor, range(2_000_000, 2_000_000 + a.tune_seeds))
        oracle_flat, _ = best_static([held], range(3_000_000, 3_000_024), randomize=False)
        seeds = range(a.eval_seeds)
        res, cur = {}, {}

        def record(method, sessions):
            res[method] = np.array([s.improvement for s in sessions])
            cur[method] = np.median([[s.curve_at(g * s.budget) for g in grid] for s in sessions], axis=0)

        for method, p in params.items():
            record(method, [run_baseline(method, p, [held], a.budget_factor, s, False) for s in seeds])
        record("oracle_prior", [run_baseline("prior_abort_local",
                                             {"flat": oracle_flat, "detour_limit": params["prior_abort_local"]["detour_limit"]},
                                             [held], a.budget_factor, s, False) for s in seeds])
        agent_scores = []
        for k in range(a.agent_seeds):
            agent, log = train_agent(train, a.budget_factor, a.iters, a.sessions, k)
            agent.save(os.path.join(a.out, f"ppo_heldout_{name}_{k}.npz"))
            sessions = [run_agent(agent, [held], a.budget_factor, s) for s in seeds]
            agent_scores.append(np.array([s.improvement for s in sessions]))
            if k == 0:
                record("ppo", sessions)
        res["ppo"] = np.mean(agent_scores, axis=0)   # per design-seed, averaged over training runs
        entry = {m: _stats(v) for m, v in res.items()}
        entry["ppo"]["per_training_run_median"] = [round(float(np.median(v)), 4) for v in agent_scores]
        real = [m for m in res if m not in ("ppo", "oracle_prior")]
        strongest = max(real, key=lambda m: res[m].mean())
        entry["_strongest_baseline"] = strongest
        entry["_ppo_vs_strongest"] = _paired(res["ppo"], res[strongest])
        entry["_ppo_vs"] = {m: _paired(res["ppo"], res[m]) for m in real}
        entry["_params"] = {k: v for k, v in params.items()}
        report[name] = entry
        curves[name] = {m: c.tolist() for m, c in cur.items()}
        print(name, json.dumps({m: entry[m]["median"] for m in res}), "| strongest baseline:",
              strongest, entry["_ppo_vs_strongest"], flush=True)
        tag = "_" + "_".join(a.only) if a.only else ""
        json.dump(report, open(os.path.join(a.out, f"lodo{tag}.json"), "w"), indent=1)
        json.dump({"grid": grid.tolist(), "curves": curves},
                  open(os.path.join(a.out, f"curves{tag}.json"), "w"))


if __name__ == "__main__":
    main()
