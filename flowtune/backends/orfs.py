"""OpenROAD-flow-scripts (ORFS) backend: the real flow.

Probe (runs the default flow once on a tiny design, prints what was parsed):

    python -m flowtune.backends.orfs --platform sky130hd --design gcd --clock-period 8.0

How it works
  * each run is an ORFS FLOW_VARIANT, so runs live side by side
  * a stage is `make <stage>` with every knob chosen so far passed as a make
    variable (command-line variables override config.mk assignments)
  * cost is wall-clock minutes of the make call
  * metrics come from the METRICS2.1 JSON files ORFS writes into
    logs/<platform>/<design>/<variant>/
  * rollback is `make clean_<stage>`
  * a stage that exceeds `timeout_minutes` is killed and counts as failed
"""
import glob
import json
import os
import re
import signal
import subprocess
import time
import uuid

from .base import FlowBackend, StageResult
from ..knobs import STAGES

# Our metric name -> METRICS2.1 keys, most final first; the first one present
# wins. Verified on openroad/orfs:latest (pulled 2026-11-27) with sky130hd/gcd.
_KEYS = {
    "cell_area": ["synth__design__instance__area__stdcell"],
    "area": ["finish__design__core__area", "floorplan__design__core__area"],
    "wns": ["finish__timing__setup__ws", "globalroute__timing__setup__ws",
            "cts__timing__setup__ws", "detailedplace__timing__setup__ws",
            "placeopt__timing__setup__ws", "floorplan__timing__setup__ws"],
    "skew": ["finish__clock__skew__setup", "cts__clock__skew__setup"],
    "power": ["finish__power__total", "globalroute__power__total", "cts__power__total",
              "detailedplace__power__total", "floorplan__power__total"],
    "drc": ["detailedroute__route__drc_errors"],
    # RePlAce's routability estimate after global placement (reported when
    # GPL_ROUTABILITY_DRIVEN=1). The global router later reports detour ratios.
    "congestion": ["globalplace__gpl__routability__congestion"],
    "detour": ["globalroute__global_route__detour__ratio__worst_1pct_mean"],
}


class ORFSBackend(FlowBackend):
    def __init__(self, work_dir, platform, design, clock_period, make_cmd=("scripts/orfs_make.sh",),
                 design_config=None, timeout_minutes=180, reference=None, threads=None,
                 set_clock=False, util_base=None):
        """
        work_dir       host directory that receives ORFS outputs (WORK_HOME)
        platform       e.g. sky130hd, nangate45, asap7
        design         design nickname, e.g. gcd, ibex
        clock_period   as in the design's constraint.sdc, in the platform's
                       time unit (used only to normalise slack)
        make_cmd       command that runs ORFS make with the given arguments;
                       scripts/orfs_make.sh does it inside Docker
        reference      cached result of the default flow; computed (one full run) if None
        set_clock      force the SDC clock period to `clock_period` (the wrapper
                       rewrites a copy of the design's constraint.sdc)
        util_base      the design's own CORE_UTILIZATION. The knob's values are
                       centred on 50, so the value passed to make is
                       knob - 50 + util_base; logs keep the nominal knob value.
        """
        self.work_dir = os.path.abspath(work_dir)
        self.platform, self.design = platform, design
        self.design_config = design_config or f"designs/{platform}/{design}/config.mk"
        self.period = float(clock_period)
        self.make_cmd = [os.path.abspath(make_cmd[0])] + list(make_cmd[1:]) \
            if os.path.exists(make_cmd[0]) else list(make_cmd)
        self.timeout = timeout_minutes * 60
        self.reference = reference
        self.threads = threads
        self.last_output = ""
        self.timed_out = False
        self.util_offset = 0 if util_base is None else int(util_base) - 50
        self.extra_env = {}
        if set_clock:
            self.extra_env = {"ORFS_CLK_PERIOD": str(clock_period),
                              "ORFS_SDC_SRC": f"designs/{platform}/{design}/constraint.sdc"}

    # ----------------------------------------------------------------- setup
    def open(self, seed=None):
        if self.reference is None:
            s, m = self.start(), {}
            for stage in STAGES:
                s, res = self.run_stage(s, stage, {})
                m.update(res.metrics)
                if not res.ok:
                    raise RuntimeError(f"default flow failed at {stage}: {res.metrics}")
            self.reference = {k: m[k] for k in ("area", "power", "wns") if k in m}
            self.reference["cell_area"] = m.get("cell_area", m.get("area"))
            self.reference["clock_period"] = self.period
        return dict(self.reference)

    def cap_stage_minutes(self, minutes):
        """Session hook: never let one stage run past the remaining budget."""
        self._cap = max(0.5, float(minutes)) * 60.0

    def default_knobs(self, stage):
        return {}  # no overrides: the design's own config.mk is the default flow

    # ------------------------------------------------------------------ runs
    def start(self):
        return {"variant": "ft_" + uuid.uuid4().hex[:10]}

    def _make(self, variant, target, knobs):
        cmd = self.make_cmd + [f"DESIGN_CONFIG={self.design_config}", f"FLOW_VARIANT={variant}"]
        if self.threads:
            cmd.append(f"NUM_CORES={self.threads}")
        for k, v in knobs.items():
            if k == "CORE_UTILIZATION":
                v = v + self.util_offset
            cmd.append(f"{k}={v}")
        cmd.append(target)
        t0 = time.time()
        name = "ft_" + uuid.uuid4().hex[:12]
        env = dict(os.environ, ORFS_WORK=self.work_dir, ORFS_CONTAINER=name, **self.extra_env)
        # own session, so a timeout can kill make and everything under it
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env=env, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=min(self.timeout, getattr(self, "_cap", self.timeout)))
            code = proc.returncode
            self.last_output = (out or "")[-4000:]
        except subprocess.TimeoutExpired:
            code = -1
            self.last_output = f"timeout after {self.timeout / 60:.0f} min"
            self.timed_out = True
            for cleanup in (lambda: os.killpg(proc.pid, signal.SIGKILL),
                            # Docker: the client dies, the container does not
                            lambda: subprocess.run(["docker", "kill", name], capture_output=True),
                            lambda: proc.communicate(timeout=30)):
                try:
                    cleanup()
                except Exception:
                    pass  # e.g. no Docker on an Apptainer cluster
        return code, (time.time() - t0) / 60.0

    def _metrics(self, variant):
        d = os.path.join(self.work_dir, "logs", self.platform, self.design, variant)
        raw = {}
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                raw.update(json.load(open(path)))
            except (OSError, ValueError):
                pass
        out = {}
        for name, keys in _KEYS.items():
            for key in keys:
                if key in raw:
                    out[name] = float(raw[key])
                    break
        return out, raw

    def run_stage(self, state, stage, knobs):
        self.timed_out = False
        code, minutes = self._make(state["variant"], stage, knobs)
        metrics, _ = self._metrics(state["variant"])
        if self.timed_out:
            metrics["timeout"] = 1
        ok = code == 0 and metrics.get("drc", 0) == 0
        if code != 0 and "drc" not in metrics:
            metrics["drc"] = 1  # treat a crashed stage as a failed run
        return dict(state), StageResult(metrics, minutes, ok)

    def discard(self, state, stage):
        self._make(state["variant"], "clean_route" if stage == "grt" else f"clean_{stage}", {})


def _probe():
    import argparse
    ap = argparse.ArgumentParser(description="Run the default flow once and show what was parsed.")
    ap.add_argument("--work-dir", default="orfs_work")
    ap.add_argument("--platform", default="sky130hd")
    ap.add_argument("--design", default="gcd")
    ap.add_argument("--clock-period", type=float, required=True)
    ap.add_argument("--make-cmd", default="scripts/orfs_make.sh")
    a = ap.parse_args()
    b = ORFSBackend(a.work_dir, a.platform, a.design, a.clock_period, a.make_cmd.split())
    s = b.start()
    print("variant", s["variant"], flush=True)
    for stage in STAGES:
        s, res = b.run_stage(s, stage, {})
        print(f"{stage:10s} ok={res.ok} minutes={res.minutes:6.2f} metrics={res.metrics}", flush=True)
        if not res.ok:
            print(b.last_output)
            break
    found, raw = b._metrics(s["variant"])
    print(f"\n{len(raw)} raw metric keys; ours missing:", [k for k in _KEYS if k not in found])
    for k in sorted(raw):
        print("  ", k, "=", raw[k])


if __name__ == "__main__":
    _probe()
