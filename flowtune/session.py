"""Budget and incumbent accounting, shared by the RL environment and every
baseline so that all methods are charged in exactly the same way.

A session = one design + a fixed compute budget (minutes). Within it a method
may start any number of runs, advance them stage by stage, roll one back, or
drop it. The score is the improvement of the best completed, DRC-clean run
over the default flow:  (ref_cost - best_cost) / ref_cost.
A stage that would overrun the budget does not count.
"""
from .costs import ppa_cost
from .knobs import STAGES, stage_knobs


class Run:
    def __init__(self, state):
        self.states = [state]      # states[i] = state before stage i
        self.metric_stack = [{}]
        self.knobs = {}
        self.minutes = 0.0
        self.alive = True
        self.cost = None           # final PPA cost once finished

    @property
    def stage_idx(self):
        return len(self.states) - 1

    @property
    def stage(self):
        return STAGES[self.stage_idx]

    @property
    def metrics(self):
        return self.metric_stack[-1]


class Session:
    def __init__(self, backend, budget_minutes, seed=None, budget_factor=None):
        self.backend = backend
        self.ref = backend.open(seed)
        if budget_factor is not None:
            budget_minutes = budget_factor * self.ref["default_minutes"]
        self.budget = float(budget_minutes)
        self.remaining = float(budget_minutes)
        self.ref_cost = ppa_cost({**self.ref, "drc": 0}, self.ref)
        self.best_cost = self.ref_cost
        self.best_knobs = None
        self.n_runs = self.n_finished = self.n_failed = 0
        self.curve = [(0.0, 0.0)]  # (minutes used, improvement)

    @property
    def used(self):
        return self.budget - self.remaining

    @property
    def exhausted(self):
        return self.remaining <= 0.0

    @property
    def improvement(self):
        return (self.ref_cost - self.best_cost) / self.ref_cost

    def new_run(self):
        self.n_runs += 1
        return Run(self.backend.start())

    def advance(self, run, cfg):
        """Run the next stage of `run` with knob settings `cfg`.
        Returns (StageResult or None if the budget ran out, gain)."""
        assert run.alive and not self.exhausted
        stage = run.stage
        knobs = {**run.knobs, **cfg}
        if hasattr(self.backend, "cap_stage_minutes"):
            self.backend.cap_stage_minutes(self.remaining)   # real flow: do not run past the budget
        state, res = self.backend.run_stage(run.states[-1], stage, knobs)
        if res.minutes > self.remaining:
            self.remaining = 0.0
            run.alive = False
            return None, 0.0
        self.remaining -= res.minutes
        run.minutes += res.minutes
        if not res.ok:
            run.alive = False
            self.n_failed += 1
            return res, 0.0
        run.knobs = knobs
        run.states.append(state)
        run.metric_stack.append({**run.metrics, **res.metrics})
        gain = 0.0
        if stage == STAGES[-1]:
            run.alive = False
            run.cost = ppa_cost(run.metrics, self.ref)
            self.n_finished += 1
            if run.cost is not None and run.cost < self.best_cost:
                gain = (self.best_cost - run.cost) / self.ref_cost
                self.best_cost, self.best_knobs = run.cost, dict(run.knobs)
                self.curve.append((self.used, self.improvement))
        return res, gain

    def rollback(self, run):
        """Throw away the last completed stage of `run` (its cost stays paid)."""
        assert run.alive and run.stage_idx >= 1
        state = run.states.pop()
        run.metric_stack.pop()
        stage = run.stage
        for k in stage_knobs(stage):
            run.knobs.pop(k.name, None)
        self.backend.discard(state, stage)

    def curve_at(self, minutes):
        """Improvement achieved within the first `minutes` of the session."""
        best = 0.0
        for t, v in self.curve:
            if t <= minutes:
                best = v
        return best
