"""Baselines the RL agent has to beat under the same budget.

Each takes a Session and a numpy Generator and spends the whole budget.
"""
import numpy as np

from .costs import proxy_cost, rel_detour
from .knobs import KNOBS, STAGE_CONFIGS, STAGES, random_config


def _full_random(rng):
    return {s: random_config(s, rng) for s in STAGES}


def _advance_to(session, run, plan, stop_before):
    """Advance run until its next stage is `stop_before` (or it ends)."""
    while run.alive and not session.exhausted and run.stage != stop_before:
        session.advance(run, plan[run.stage])
        if run.stage_idx == len(STAGES):
            break


def _finish(session, run, plan):
    while run.alive and not session.exhausted:
        session.advance(run, plan[run.stage])


def random_search(session, rng):
    """Full runs with uniformly random knobs. Never aborts."""
    while not session.exhausted:
        _finish(session, session.new_run(), _full_random(rng))


def _doomed(run, ref, detour_limit):
    """The hand-written abort rule: after global routing, give up if detour
    is more than `detour_limit` times the design's default run."""
    return run.alive and "detour" in run.metrics and rel_detour(run.metrics, ref) > detour_limit


def threshold_abort(session, rng, detour_limit=1.15):
    """Random search plus the rule an engineer would write by hand: do not
    pay for detailed routing if global-route detour looks too high."""
    while not session.exhausted:
        run, plan = session.new_run(), _full_random(rng)
        _advance_to(session, run, plan, "route")
        if _doomed(run, session.ref, detour_limit):
            continue
        _finish(session, run, plan)


def successive_halving(session, rng, n=9, eta=3, rungs=("cts", "route")):
    """Synchronous successive halving with flow stages as the fidelity axis
    (the idea behind Hyperband/ASHA). Start n random configurations, run them
    up to each rung, keep the best 1/eta by proxy cost, finish the survivors.
    Brackets repeat until the budget is gone."""
    while not session.exhausted:
        cands = [(session.new_run(), _full_random(rng)) for _ in range(n)]
        for rung in rungs:
            for run, plan in cands:
                if session.exhausted:
                    return
                _advance_to(session, run, plan, rung)
            cands = [c for c in cands if c[0].alive]
            cands.sort(key=lambda c: proxy_cost(c[0].metrics, session.ref))
            cands = cands[: max(1, len(cands) // eta)]
        for run, plan in cands:
            if session.exhausted:
                return
            _finish(session, run, plan)


def _flat(plan):
    return {k: v for cfg in plan.values() for k, v in cfg.items()}


def _plan(flat):
    return {s: {k.name: flat[k.name] for k in KNOBS if k.stage == s} for s in STAGES}


def tpe(session, rng, gamma=0.25, n_startup=6, n_candidates=24, prune=True,
        rungs=("cts", "route"), fail_score=3.0):
    """Tree-structured Parzen Estimator for categorical knobs, with median
    pruning on the proxy cost at each rung. Self-contained (numpy only), so it
    runs wherever the rest does; it follows Bergstra et al. 2011 with
    independent per-knob categorical densities and a uniform prior.
    Past configurations are split into the best `gamma` fraction and the rest;
    the next one maximises the likelihood ratio good/bad among samples drawn
    from the good density."""
    obs, rung_hist = [], {r: [] for r in rungs}
    while not session.exhausted:
        if len(obs) < n_startup:
            flat = _flat(_full_random(rng))
        else:
            ranked = sorted(obs, key=lambda o: o[1])
            n_good = max(1, int(np.ceil(gamma * len(ranked))))
            good, bad = ranked[:n_good], ranked[n_good:]
            dens = {}
            for k in KNOBS:
                lg = np.array([1.0 + sum(o[0][k.name] == v for o in good) for v in k.values])
                lb = np.array([1.0 + sum(o[0][k.name] == v for o in bad) for v in k.values])
                dens[k.name] = (lg / lg.sum(), lb / lb.sum())
            best, best_score = None, -np.inf
            for _ in range(n_candidates):
                idx = {k.name: int(rng.choice(len(k.values), p=dens[k.name][0])) for k in KNOBS}
                score = sum(np.log(dens[n][0][i]) - np.log(dens[n][1][i]) for n, i in idx.items())
                if score > best_score:
                    best, best_score = idx, score
            flat = {k.name: k.values[best[k.name]] for k in KNOBS}
        plan, run, score = _plan(flat), session.new_run(), None
        while run.alive and not session.exhausted:
            res, _ = session.advance(run, plan[run.stage])
            if res is None:
                break
            if not res.ok:
                score = fail_score
            elif run.alive and run.stage in rungs:
                proxy = proxy_cost(run.metrics, session.ref)
                hist = rung_hist[run.stage]
                hist.append(proxy)
                if prune and len(hist) > n_startup and proxy > np.median(hist):
                    score = proxy
                    break
        if run.cost is not None:
            score = run.cost
        if score is not None:
            obs.append((flat, score))


def prior_abort_local(session, rng, flat=None, detour_limit=1.15):
    """The strongest non-learning transfer baseline: start from the static
    configuration that was best on prior designs, hill-climb one knob at a
    time, and apply the detour abort rule to every candidate."""
    best = dict(flat) if flat else {k.name: k.default for k in KNOBS}
    first = True
    while not session.exhausted:
        cand = dict(best)
        if not first:
            k = KNOBS[int(rng.integers(len(KNOBS)))]
            cand[k.name] = k.values[int(rng.integers(len(k.values)))]
            if cand == best:
                continue
        plan, run, before = _plan(cand), session.new_run(), session.best_cost
        _advance_to(session, run, plan, "route")
        if not first and _doomed(run, session.ref, detour_limit):
            continue
        first = False
        _finish(session, run, plan)
        if session.best_cost < before:
            best = cand


def prior_local_search(session, rng, flat=None):
    """Transfer baseline: the fairest opponent for a pre-trained agent.
    Start from the single static configuration that was best on prior designs
    (found by tune_baselines.py), then hill-climb: change one knob of the best
    configuration so far, keep the change if the result improves.
    Without `flat` it starts from the knob defaults."""
    best = dict(flat) if flat else {k.name: k.default for k in KNOBS}
    first = True
    while not session.exhausted:
        cand = dict(best)
        if not first:
            k = KNOBS[int(rng.integers(len(KNOBS)))]
            cand[k.name] = k.values[int(rng.integers(len(k.values)))]
            if cand == best:
                continue
        first = False
        before = session.best_cost
        _finish(session, session.new_run(), _plan(cand))
        if session.best_cost < before:
            best = cand


BASELINES = {
    "prior_local_search": prior_local_search,
    "prior_abort_local": prior_abort_local,
    "random": random_search,
    "threshold_abort": threshold_abort,
    "successive_halving": successive_halving,
    "tpe": tpe,
}
assert all(len(STAGE_CONFIGS[s]) >= 1 for s in STAGES)
