"""The MDP. One episode = one session (one design, one compute budget).

Step: the agent looks at the current run after its last completed stage and
picks one of
    0 .. MAX_CONFIGS-1   knob setting for the next stage (then that stage runs)
    ABORT                drop this run and start a fresh one
    ROLLBACK             discard the last stage and choose its knobs again
Reward: improvement of the session's best result when a run finishes
(as a fraction of the default flow's cost), else 0. The sum of rewards over
an episode is therefore exactly the session score, and compute cost enters
through the hard budget instead of a hand-tuned penalty weight.

Follows the Gymnasium API (reset/step return 2- and 5-tuples); it inherits
from gymnasium.Env when gymnasium is installed and works without it.
"""
import numpy as np

from .knobs import KNOBS, MAX_CONFIGS, STAGE_CONFIGS, STAGES
from .session import Session

try:  # optional
    import gymnasium as gym
    _Base = gym.Env
except ImportError:  # pragma: no cover
    gym = None
    _Base = object

ABORT = MAX_CONFIGS
ROLLBACK = MAX_CONFIGS + 1
N_ACTIONS = MAX_CONFIGS + 2
_FEATS = ("cell_area", "area", "wns", "congestion", "skew", "detour", "power")
OBS_DIM = len(STAGES) + 2 * len(_FEATS) + len(KNOBS) + 4


class FlowTuneEnv(_Base):
    def __init__(self, backend, budget_minutes=120.0, max_rollbacks=2, budget_factor=None):
        """budget_factor: if set, the budget is this multiple of the design's
        default run time (ref["default_minutes"]) instead of budget_minutes."""
        self.backend = backend
        self.budget = budget_minutes
        self.budget_factor = budget_factor
        self.max_rollbacks = max_rollbacks
        self.session = self.run = None
        if gym is not None:
            self.observation_space = gym.spaces.Box(-5.0, 5.0, (OBS_DIM,), np.float32)
            self.action_space = gym.spaces.Discrete(N_ACTIONS)

    # ------------------------------------------------------------------ API
    def reset(self, seed=None, options=None):
        self.session = Session(self.backend, self.budget, seed, budget_factor=self.budget_factor)
        self._new_run()
        return self._obs(), {"action_mask": self.action_mask()}

    def step(self, action):
        action = int(action)
        assert self.action_mask()[action], f"invalid action {action} at stage {self.run.stage}"
        s, reward = self.session, 0.0
        if action == ABORT:
            self._new_run()
        elif action == ROLLBACK:
            s.rollback(self.run)
            self.rollbacks_left -= 1
        else:
            cfg = STAGE_CONFIGS[self.run.stage][action]
            _, reward = s.advance(self.run, cfg)
            if not self.run.alive and not s.exhausted:
                self._new_run()
        done = s.exhausted
        info = {"action_mask": self.action_mask(), "improvement": s.improvement,
                "minutes_used": s.used}
        return self._obs(), float(reward), done, False, info

    def action_mask(self):
        m = np.zeros(N_ACTIONS, dtype=bool)
        r = self.run
        if self.session.exhausted or not r.alive:
            m[0] = True  # terminal; never used
            return m
        m[: len(STAGE_CONFIGS[r.stage])] = True
        if r.stage_idx >= 1:
            m[ABORT] = True
            prev = STAGES[r.stage_idx - 1]
            if self.rollbacks_left > 0 and len(STAGE_CONFIGS[prev]) > 1:
                m[ROLLBACK] = True
        return m

    # ------------------------------------------------------------- internals
    def _new_run(self):
        self.run = self.session.new_run()
        self.rollbacks_left = self.max_rollbacks

    def _obs(self):
        s, r, ref = self.session, self.run, self.session.ref
        o = np.zeros(OBS_DIM, dtype=np.float32)
        i = 0
        if r.alive:
            o[r.stage_idx] = 1.0
        i += len(STAGES)
        m = r.metrics
        scale = {"cell_area": ref["cell_area"], "area": ref["area"], "wns": ref["clock_period"],
                 "congestion": ref.get("congestion", 1.0), "skew": ref["clock_period"],
                 "detour": ref.get("detour", 1.0), "power": ref["power"]}
        for f in _FEATS:
            if f in m:
                o[i] = m[f] / scale[f]
                o[i + 1] = 1.0
            i += 2
        for k in KNOBS:
            o[i] = k.norm(r.knobs[k.name]) if k.name in r.knobs else -1.0
            i += 1
        o[i] = s.remaining / s.budget
        o[i + 1] = s.improvement
        o[i + 2] = self.rollbacks_left / max(1, self.max_rollbacks)
        o[i + 3] = r.minutes / s.budget
        return np.clip(o, -5.0, 5.0)
