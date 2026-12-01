"""Run ONE budgeted tuning session of one method on the real flow.

    python3 -m flowtune.realrun --model models/aes.json --design aes --util-base 35 \
        --method ppo --lodo results/lodo/lodo.json --policy results/lodo/ppo_heldout_aes_0.npz \
        --seed 0 --work-dir ~/scratch/real_aes_ppo_0 --out logs/real_aes_ppo_0.jsonl \
        --make-cmd "bash scripts/orfs_make_apptainer.sh"

The design must be the one that was held out when the policy, the baseline
hyperparameters and the prior configuration in --lodo were learned, so nothing
used here has seen this design's data. The budget is --budget-factor times the
design's default run time, in wall-clock minutes; a stage is cut off at the
same limit the logged batches used, and never runs past the budget.

Output: one JSON line per stage executed, then a final summary line.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

from .backends.base import FlowBackend
from .baselines import BASELINES
from .env import N_ACTIONS, OBS_DIM, FlowTuneEnv
from .session import Session


class Recording(FlowBackend):
    """Pass-through backend that writes every stage call to a file."""

    def __init__(self, inner, path):
        self.inner, self.f, self.t0 = inner, open(path, "a"), time.time()

    def open(self, seed=None):
        return self.inner.open(seed)

    def start(self):
        return self.inner.start()

    def default_knobs(self, stage):
        return self.inner.default_knobs(stage)

    def discard(self, state, stage):
        self.inner.discard(state, stage)

    def run_stage(self, state, stage, knobs):
        new_state, res = self.inner.run_stage(state, stage, knobs)
        self.f.write(json.dumps({"t_min": (time.time() - self.t0) / 60.0, "stage": stage,
                                 "run": str(state.get("variant", id(state))) if isinstance(state, dict) else "",
                                 "knobs": knobs, "minutes": res.minutes, "ok": res.ok,
                                 "metrics": res.metrics}) + "\n")
        self.f.flush()
        return new_state, res

    def __getattr__(self, name):          # cap_stage_minutes etc.
        return getattr(self.inner, name)


def make_backend(a, model):
    if a.backend == "fitted":
        from .backends.fitted import FittedBackend
        return FittedBackend([model], randomize=False)
    from .backends.orfs import ORFSBackend
    limit = model["stages"]["route"]["fail_minutes"]
    return ORFSBackend(work_dir=a.work_dir, platform=a.platform, design=a.design,
                       clock_period=model["ref"]["clock_period"], make_cmd=a.make_cmd.split(),
                       reference=dict(model["ref"]), threads=a.threads, timeout_minutes=limit,
                       util_base=a.util_base, set_clock=a.set_clock)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fitted model of this design (for its reference run)")
    ap.add_argument("--design", required=True)
    ap.add_argument("--platform", default="sky130hd")
    ap.add_argument("--util-base", type=int, default=None)
    ap.add_argument("--set-clock", action="store_true")
    ap.add_argument("--method", required=True)
    ap.add_argument("--lodo", default=None, help="lodo.json with the tuned baseline parameters")
    ap.add_argument("--policy", default=None, help="PPO weights (.npz) for --method ppo")
    ap.add_argument("--budget-factor", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["orfs", "fitted"], default="orfs")
    ap.add_argument("--work-dir", default="orfs_work_real")
    ap.add_argument("--make-cmd", default="scripts/orfs_make.sh")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model = json.load(open(a.model))
    name = model.get("name", a.design)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    backend = Recording(make_backend(a, model), a.out)
    t0 = time.time()
    if a.method == "ppo":
        from .ppo import PPOAgent
        agent = PPOAgent(OBS_DIM, N_ACTIONS, seed=a.seed).load(a.policy)
        env = FlowTuneEnv(backend, budget_factor=a.budget_factor)
        obs, info = env.reset(seed=a.seed)
        done = False
        while not done:
            act, _ = agent.act(obs, info["action_mask"])
            obs, _, done, _, info = env.step(act)
        session = env.session
    else:
        params = {}
        if a.lodo:
            params = json.load(open(a.lodo))[name]["_params"].get(a.method, {})
        session = Session(backend, 0.0, a.seed, budget_factor=a.budget_factor)
        BASELINES[a.method](session, np.random.default_rng(a.seed + 7919), **params)
    summary = {"summary": True, "design": name, "method": a.method, "seed": a.seed,
               "budget_minutes": session.budget, "wall_minutes": (time.time() - t0) / 60.0,
               "improvement": session.improvement, "best_cost": session.best_cost,
               "ref_cost": session.ref_cost, "best_knobs": session.best_knobs,
               "runs_started": session.n_runs, "runs_finished": session.n_finished,
               "runs_failed": session.n_failed, "curve": session.curve}
    with open(a.out, "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps({k: summary[k] for k in ("design", "method", "seed", "improvement", "best_cost",
                                              "runs_started", "runs_finished", "wall_minutes")}))
    if a.backend == "orfs" and not a.keep_work:
        shutil.rmtree(a.work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
