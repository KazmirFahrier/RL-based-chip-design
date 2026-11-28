"""Train the PPO agent on the surrogate backend.

    python -m flowtune.train --iters 300 --out results/ppo.npz
"""
import argparse
import json
import os

from .backends import SurrogateBackend
from .env import FlowTuneEnv
from .ppo import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/ppo.npz")
    args = ap.parse_args()
    agent, log = train(lambda: FlowTuneEnv(SurrogateBackend(), args.budget),
                       iters=args.iters, sessions_per_iter=args.sessions, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    agent.save(args.out)
    with open(os.path.splitext(args.out)[0] + "_log.json", "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main()
