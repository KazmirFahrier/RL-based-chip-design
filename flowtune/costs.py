"""Scalar objectives. Lower is better; the default flow scores about 1.0."""

TIMING_WEIGHT = 10.0      # cost per (setup violation / clock period)
CONGESTION_WEIGHT = 2.0   # proxy only
CONGESTION_SAFE = 0.9
DETOUR_WEIGHT = 2.0       # proxy only; global-route detour ratio above 1.0


def ppa_cost(m, ref, w_area=0.5, w_power=0.5):
    """Final post-route cost, or None if the run is not DRC clean."""
    if m.get("drc", 0) > 0:
        return None
    viol = max(0.0, -m["wns"]) / ref["clock_period"]
    return (w_area * m["area"] / ref["area"]
            + w_power * m["power"] / ref["power"]
            + TIMING_WEIGHT * viol)


def rel_detour(m, ref):
    """Global-route detour relative to the design's default run (1.0 = same).
    The raw value is design-specific: 1.25 on Ibex, 1.94 on aes."""
    return m["detour"] / ref.get("detour", 1.0)


def proxy_cost(m, ref):
    """Estimate of the final cost from whatever an intermediate stage reports.
    Used by early-stopping baselines to rank partial runs. Congestion signals
    are taken relative to the design's default run."""
    a = m["area"] / ref["area"] if "area" in m else 1.0
    p = m["power"] / ref["power"] if "power" in m else a
    c = 0.5 * a + 0.5 * p
    if "wns" in m:
        c += TIMING_WEIGHT * max(0.0, -m["wns"]) / ref["clock_period"]
    if "detour" in m:      # after global routing: the sharper signal
        c += DETOUR_WEIGHT * max(0.0, rel_detour(m, ref) - 1.0)
    elif "congestion" in m:
        c += CONGESTION_WEIGHT * max(0.0, m["congestion"] / ref.get("congestion", 1.0) - 1.0)
    return c
