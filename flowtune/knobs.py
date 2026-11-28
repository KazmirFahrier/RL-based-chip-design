"""Knob space. Each knob belongs to the flow stage that consumes it.

Names are OpenROAD-flow-scripts (ORFS) make variables; all nine exist in
flow/scripts/variables.yaml of openroad/orfs:latest (checked 2026-11-27).
Ranges are centred on designs/sky130hd/ibex/config.mk (utilization 50,
density add-on 0.25, CTS cluster size 20, diameter 50). CTS_BUF_DISTANCE has
no value in that config; its range here is a guess to be refined.
Utilization stops at 60: on the first real batch (2026-11-27) a 60% run took
48 minutes of detailed routing against 15 for the default 50%.
"""
from dataclasses import dataclass
from itertools import product

# "grt" is global routing, "route" is detailed routing (the expensive stage).
STAGES = ("synth", "floorplan", "place", "cts", "grt", "route", "finish")


@dataclass(frozen=True)
class Knob:
    name: str
    stage: str
    values: tuple
    default: object

    def norm(self, v):
        """Position of value v in [0, 1]."""
        i = self.values.index(v)
        return i / (len(self.values) - 1) if len(self.values) > 1 else 0.0


KNOBS = (
    Knob("ABC_AREA", "synth", (0, 1), 0),
    Knob("CORE_UTILIZATION", "floorplan", (40, 45, 50, 55, 60), 50),
    Knob("CORE_ASPECT_RATIO", "floorplan", (1.0, 1.5), 1.0),
    Knob("PLACE_DENSITY_LB_ADDON", "place", (0.15, 0.25, 0.35, 0.45), 0.25),
    Knob("GPL_TIMING_DRIVEN", "place", (0, 1), 1),
    Knob("GPL_ROUTABILITY_DRIVEN", "place", (0, 1), 1),
    Knob("CTS_BUF_DISTANCE", "cts", (60, 100, 140), 100),
    Knob("CTS_CLUSTER_SIZE", "cts", (10, 20, 40), 20),
    Knob("CTS_CLUSTER_DIAMETER", "cts", (50, 100, 200), 50),
)
KNOB_BY_NAME = {k.name: k for k in KNOBS}


def stage_knobs(stage):
    return [k for k in KNOBS if k.stage == stage]


def stage_configs(stage):
    """All joint settings of one stage's knobs, as a list of dicts.
    A stage without knobs has exactly one (empty) config."""
    ks = stage_knobs(stage)
    return [dict(zip([k.name for k in ks], combo))
            for combo in product(*[k.values for k in ks])]


STAGE_CONFIGS = {s: stage_configs(s) for s in STAGES}
MAX_CONFIGS = max(len(c) for c in STAGE_CONFIGS.values())
DEFAULTS = {k.name: k.default for k in KNOBS}


def default_config(stage):
    return {k.name: k.default for k in stage_knobs(stage)}


def random_config(stage, rng):
    cfgs = STAGE_CONFIGS[stage]
    return cfgs[int(rng.integers(len(cfgs)))]
