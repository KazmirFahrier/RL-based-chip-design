"""Replay a simulator fitted to real run logs (see flowtune/fit.py).

One backend can hold several designs. open(seed) picks one (and, with
randomize=True, perturbs it) so a policy can be trained across designs and
tested on one it has never seen.
"""
import json

import numpy as np

from .base import FlowBackend, StageResult
from ..fit import _ROUTE_INPUTS, _SPEC, features, knob_vec
from ..knobs import STAGES


def load_models(paths):
    return [json.load(open(p)) for p in paths]


class FittedBackend(FlowBackend):
    def __init__(self, models, randomize=False, coef_jitter=0.15, fail_shift=0.7,
                 time_jitter=0.2):
        self.models = models
        self.randomize = randomize
        self.coef_jitter, self.fail_shift, self.time_jitter = coef_jitter, fail_shift, time_jitter
        self.rng = np.random.default_rng(0)
        self.m = None

    # ----------------------------------------------------------------- setup
    def open(self, seed=None):
        self.rng = np.random.default_rng(seed)
        base = self.models[int(self.rng.integers(len(self.models)))]
        self.m = base
        self.scale = {}      # per (stage, target) multiplicative jitter on non-intercept weights
        self.fail_bias = 0.0
        self.time_scale = 1.0
        if self.randomize:
            for stage, e in base["stages"].items():
                for t in list(e.get("targets", {})) + ["log_minutes"]:
                    self.scale[(stage, t)] = 1.0 + self.rng.normal(0, self.coef_jitter)
            self.fail_bias = float(self.rng.normal(0, self.fail_shift))
            self.time_scale = float(np.exp(self.rng.normal(0, self.time_jitter)))
        ref = dict(base["ref"])
        ref["default_minutes"] = ref["default_minutes"] * self.time_scale
        self.ref = ref
        return dict(ref)

    def _predict(self, stage, target, names, f):
        e = self.m["stages"][stage]
        spec = e["log_minutes"] if target == "log_minutes" else e["targets"][target]
        w = np.asarray(spec["w"])
        x = np.array([f.get(n, 0.0) for n in names])
        k = self.scale.get((stage, target), 1.0)
        mean = w[0] * x[0] + k * float(w[1:] @ x[1:])
        return mean + float(self.rng.normal(0, spec["sd"]))

    # ------------------------------------------------------------------ runs
    def start(self):
        return {"norm": {}}

    def run_stage(self, state, stage, knobs):
        s = {"norm": dict(state["norm"])}
        kv = knob_vec(knobs)
        ref = self.ref
        if stage == "route":
            return s, self._route(s, kv)
        e = self.m["stages"][stage]
        targets, inputs = _SPEC[stage]
        prev = {n: s["norm"][n] for n in inputs if n in s["norm"]}
        f = features(stage, kv, prev)
        minutes = float(np.exp(self._predict(stage, "log_minutes", e["names"], f))) * self.time_scale
        for t in targets:
            if t not in e["targets"]:
                continue
            if t == "congestion" and kv["rd"] < 0.5:
                s["norm"].pop("congestion", None)   # only reported with routability-driven placement
                continue
            v = self._predict(stage, t, e["names"], f)
            if t in ("cell_area", "area", "power", "skew"):
                v = max(v, 0.01)
            if t in ("congestion", "detour"):
                v = max(v, 0.5)
            s["norm"][t] = v
        return s, StageResult(self._denorm(s["norm"], ref, final=(stage == "finish")), minutes)

    def _route(self, s, kv):
        r = self.m["stages"]["route"]
        prev = {n: s["norm"][n] for n in _ROUTE_INPUTS if n in s["norm"]}
        f = features("route", kv, prev)
        x = np.array([f.get(n, 0.0) for n in r["names"]])
        z = float(np.asarray(r["fail_w"]) @ ((x - np.asarray(r["mu"])) / np.asarray(r["sg"]))) + self.fail_bias
        failed = self.rng.random() < 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        if failed:
            m = self._denorm(s["norm"], self.ref)
            m["drc"] = 1
            m["timeout"] = 1
            return StageResult(m, r["fail_minutes"] * self.time_scale, ok=False)
        w = np.asarray(r["log_minutes"]["w"])
        logm = float(w @ x) + float(self.rng.normal(0, r["log_minutes"]["sd"]))
        minutes = min(float(np.exp(logm)), r["fail_minutes"]) * self.time_scale
        m = self._denorm(s["norm"], self.ref)
        m["drc"] = 0
        return StageResult(m, minutes)

    @staticmethod
    def _denorm(n, ref, final=False):
        m = {}
        if "cell_area" in n:
            m["cell_area"] = n["cell_area"] * ref["cell_area"]
        if "area" in n:
            m["area"] = n["area"] * ref["area"]
        if "wns" in n:
            m["wns"] = n["wns"] * ref["clock_period"]
        if "power" in n:
            m["power"] = n["power"] * ref["power"]
        if "skew" in n:
            m["skew"] = n["skew"] * ref["clock_period"]
        if "congestion" in n:
            m["congestion"] = n["congestion"]
        if "detour" in n:
            m["detour"] = n["detour"]
        if final:
            m["drc"] = 0
        return m


_ = STAGES
