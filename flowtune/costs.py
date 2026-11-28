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


def proxy_cost(m, ref):
    """Estimate of the final cost from whatever an intermediate stage reports.
    Used by early-stopping baselines to rank partial runs."""
    c = m["area"] / ref["area"] if "area" in m else 1.0
    if "wns" in m:
        c += TIMING_WEIGHT * max(0.0, -m["wns"]) / ref["clock_period"]
    if "detour" in m:      # after global routing: the sharper signal
        c += DETOUR_WEIGHT * max(0.0, m["detour"] - 1.0)
    elif "congestion" in m:
        c += CONGESTION_WEIGHT * max(0.0, m["congestion"] - CONGESTION_SAFE)
    return c
