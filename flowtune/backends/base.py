from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class StageResult:
    metrics: dict     # any of: cell_area, area, wns, congestion, skew, power, drc
    minutes: float    # compute cost charged for this stage
    ok: bool = True   # False = stage failed (e.g. DRC violations after routing)


class FlowBackend(ABC):
    """One design, many runs. A run is advanced one stage at a time.

    `state` is opaque to callers. The caller keeps every state it was given,
    so rolling back means resuming from an earlier state.
    """

    @abstractmethod
    def open(self, seed=None) -> dict:
        """Select/prepare the design. Returns the reference (default-flow)
        result: {area, power, wns, clock_period, cell_area}."""

    @abstractmethod
    def start(self):
        """Begin a new run. Returns its initial state."""

    @abstractmethod
    def run_stage(self, state, stage: str, knobs: dict):
        """Run `stage` from `state` with all knobs chosen so far.
        Returns (new_state, StageResult)."""

    def default_knobs(self, stage: str) -> dict:
        """Knob settings of the default flow for `stage`."""
        from ..knobs import default_config
        return default_config(stage)

    def discard(self, state, stage: str):
        """Called when the result of `stage` is thrown away (rollback)."""
