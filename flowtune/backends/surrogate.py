"""Synthetic stand-in for an RTL-to-GDS flow.

This is NOT a model of any real design or tool. It exists so the environment,
baselines and agents can be developed and unit-tested in seconds. It mimics
the structure that matters for the research question:

  * stages have very different costs, and routing is the expensive, variable one
  * intermediate metrics are noisy but informative about the final result
  * aggressive area settings raise congestion, which lengthens routing,
    degrades timing and can make the run fail DRC
  * designs differ, and each run carries persistent "luck"

Results on this backend only show that the plumbing works. Every claim in a
paper must come from the ORFS backend.
"""
import math

import numpy as np

from .base import FlowBackend, StageResult
from ..knobs import DEFAULTS, KNOB_BY_NAME, STAGES


class SurrogateBackend(FlowBackend):
    def __init__(self, clock_period=10.0):
        self.period = clock_period
        self.rng = np.random.default_rng(0)
        self.d = None

    # ----------------------------------------------------------------- setup
    def open(self, seed=None):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.d = {
            "cell_area": r.uniform(1.5e5, 3.0e5),   # um^2
            "crit": r.uniform(0.84, 0.96),          # logic delay / clock period
            "cong": r.uniform(0.85, 1.15),          # routing-demand factor
            "aspect_pref": r.choice([-1.0, 1.0]),
            "cts_opt": r.uniform(0.2, 0.8, size=3),
        }
        runs = [self._default_run() for _ in range(7)]
        good = [m for m in runs if m is not None] or [self._nominal_ref()]
        ref = {k: float(np.median([m[k] for m in good]))
               for k in ("area", "power", "wns", "cell_area", "detour", "congestion", "default_minutes")}
        ref["clock_period"] = self.period
        return ref

    def _default_run(self):
        s, m, minutes = self.start(), {}, 0.0
        for stage in STAGES:
            s, res = self.run_stage(s, stage, DEFAULTS)
            m.update(res.metrics)
            minutes += res.minutes
            if not res.ok:
                return None
        m["default_minutes"] = minutes
        return m

    def _nominal_ref(self):
        a = self.d["cell_area"]
        return {"area": a / 0.50, "power": a * 1e-7, "wns": 0.0, "cell_area": a,
                "detour": 1.0, "congestion": 0.8, "default_minutes": 10.0}

    # ------------------------------------------------------------------ runs
    def start(self):
        return {"z": float(self.rng.normal()), "zt": float(self.rng.normal())}

    def run_stage(self, state, stage, knobs):
        s = dict(state)
        res = getattr(self, "_" + stage)(s, knobs)
        return s, res

    def _n(self, scale):
        return float(self.rng.normal() * scale)

    def _synth(self, s, k):
        area_opt = k["ABC_AREA"] == 1
        s["cell_area"] = self.d["cell_area"] * (0.94 if area_opt else 1.0) * (1 + self._n(0.01))
        s["delay"] = self.d["crit"] * (1.05 if area_opt else 1.0) * (1 + self._n(0.01))
        wns = self.period * (1 - s["delay"] - 0.06)
        return StageResult({"cell_area": s["cell_area"], "wns": wns},
                           1.0 * (1 + abs(self._n(0.1))))

    def _floorplan(self, s, k):
        s["util"] = k["CORE_UTILIZATION"] / 100.0
        s["aspect"] = k["CORE_ASPECT_RATIO"]
        s["area"] = s["cell_area"] / s["util"]
        return StageResult({"area": s["area"]}, 0.3 * (1 + abs(self._n(0.1))))

    def _place(self, s, k):
        td, rd = k["GPL_TIMING_DRIVEN"] == 1, k["GPL_ROUTABILITY_DRIVEN"] == 1
        rho = min(0.97, s["util"] + k["PLACE_DENSITY_LB_ADDON"])
        wire = 0.06 * math.sqrt(0.50 / s["util"]) * (1 + 0.5 * (1 - rho))
        wire *= (0.85 if td else 1.0) * (1.04 if rd else 1.0)
        cong = self.d["cong"] * (0.05 + rho)
        if s["aspect"] != 1.0:
            cong *= 1 - 0.05 * self.d["aspect_pref"]
        cong *= (0.88 if rd else 1.0) * (1.03 if td else 1.0) * math.exp(0.06 * s["z"])
        s["wire"], s["cong"] = wire, cong
        wns = self.period * (1 - s["delay"] - wire) + self._n(0.01 * self.period)
        minutes = (1.5 + 0.5 * td + 0.5 * rd) * (1 + abs(self._n(0.1)))
        return StageResult({"congestion": cong * (1 + self._n(0.04)), "wns": wns}, minutes)

    def _cts(self, s, k):
        x = np.array([KNOB_BY_NAME[n].norm(k[n]) for n in
                      ("CTS_BUF_DISTANCE", "CTS_CLUSTER_SIZE", "CTS_CLUSTER_DIAMETER")])
        s["skew"] = 0.01 + 0.05 * float(np.mean((x - self.d["cts_opt"]) ** 2)) * 3
        s["buf"] = 0.02 + 0.03 * (1 - x[0]) + 0.02 * (1 - x[1])
        wns = self.period * (1 - s["delay"] - s["wire"] - s["skew"])
        return StageResult({"skew": s["skew"] * self.period * (1 + self._n(0.05)), "wns": wns},
                           1.0 * (1 + abs(self._n(0.1))))

    def _grt(self, s, k):
        over = max(0.0, s["cong"] - 0.85)
        detour = 1.0 + 0.4 * over * (1 + self._n(0.1)) + abs(self._n(0.004))
        wns = self.period * (1 - s["delay"] - s["wire"] * (1 + over) - s["skew"]) \
            + self._n(0.005 * self.period)
        return StageResult({"detour": detour, "wns": wns}, 1.2 * (1 + abs(self._n(0.1))))

    def _route(self, s, k):
        c = s["cong"]
        over = max(0.0, c - 0.85)
        p_fail = 1.0 / (1.0 + math.exp(-14.0 * (c - 1.08)))
        failed = self.rng.random() < p_fail
        minutes = (3.0 + 25.0 * over ** 1.5) * float(self.rng.lognormal(0.0, 0.25))
        if failed:
            minutes *= 1.8
        s["wire_final"] = s["wire"] * (1 + over)
        s["wns"] = self.period * (1 - s["delay"] - s["wire_final"] - s["skew"] - 0.01 * s["zt"])
        drc = int(self.rng.poisson(20) + 1) if failed else 0
        return StageResult({"drc": drc, "wns": s["wns"]}, minutes, ok=not failed)

    def _finish(self, s, k):
        power = s["cell_area"] * (1 + s["buf"]) * (1 + 2 * s["wire_final"]) * 1e-7
        return StageResult({"area": s["area"], "power": power, "wns": s["wns"], "drc": 0},
                           0.5 * (1 + abs(self._n(0.1))))
