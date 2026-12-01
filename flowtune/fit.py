"""Fit a per-design simulator of the flow from logged real runs.

    python3 -m flowtune.fit ibex='logs/ibex_ice_*.jsonl' aes='logs/ice_aes_*.jsonl' ... --out models

For every design this writes models/<name>.json: a chain of small ridge
regressions, one group per stage, that predict what the stage reports
(normalised by the design's default run) and how long it takes, from the knobs
chosen so far and the previous stage's realised values. Routing failure is a
logistic regression on the global-route detour, slack and knobs.
backends/fitted.py replays these models as a FlowBackend.

It also reports held-out fidelity (5-fold): can the model, fitted without a
run, rank that run's failure risk, routing time and final cost from its knobs?
The simulator is a data-grounded stand-in: about 100 runs per design, main
effects plus a few interactions, independent Gaussian noise. Conclusions drawn
on it have to be confirmed on the real flow.
"""
import argparse
import glob
import json
import os

import numpy as np

from .analyze import auc, load, spearman
from .costs import ppa_cost
from .knobs import DEFAULTS, KNOBS, STAGES

RIDGE = 1.0


def knob_vec(knobs):
    """Numeric coding of a full knob assignment (missing knobs -> default)."""
    k = {**DEFAULTS, **knobs}
    return {
        "abc": float(k["ABC_AREA"]),
        "u": (k["CORE_UTILIZATION"] - 50) / 10.0,
        "asp": float(k["CORE_ASPECT_RATIO"] > 1.0),
        "add": (k["PLACE_DENSITY_LB_ADDON"] - 0.30) / 0.15,
        "td": float(k["GPL_TIMING_DRIVEN"]),
        "rd": float(k["GPL_ROUTABILITY_DRIVEN"]),
        "bd": (k["CTS_BUF_DISTANCE"] - 100) / 40.0,
        "cs": np.log2(k["CTS_CLUSTER_SIZE"] / 20.0),
        "cd": np.log2(k["CTS_CLUSTER_DIAMETER"] / 100.0),
    }


# which coded knobs are known once each stage has run
_KNOWN = {
    "synth": ["abc"],
    "floorplan": ["abc", "u", "asp"],
    "place": ["abc", "u", "asp", "add", "td", "rd"],
    "cts": ["abc", "u", "asp", "add", "td", "rd", "bd", "cs", "cd"],
}
for _s in ("grt", "route", "finish"):
    _KNOWN[_s] = _KNOWN["cts"]


def features(stage, kv, prev):
    """Feature dict for predicting `stage` outputs. prev = normalised values
    realised by earlier stages."""
    f = {"1": 1.0}
    for n in _KNOWN[stage]:
        f[n] = kv[n]
    if "u" in f:
        f["u2"] = kv["u"] ** 2
    if "add" in f:
        f["u*add"] = kv["u"] * kv["add"]
        f["u*rd"] = kv["u"] * kv["rd"]
        f["add*rd"] = kv["add"] * kv["rd"]
        f["td*rd"] = kv["td"] * kv["rd"]
    for n, v in prev.items():
        f["prev_" + n] = v
    return f


# stage -> (targets, names of earlier realised values used as inputs)
_SPEC = {
    "synth": (["cell_area"], []),
    "floorplan": (["area", "wns", "power"], ["cell_area"]),
    "place": (["wns", "power", "congestion"], ["wns", "power"]),
    "cts": (["wns", "power", "skew"], ["wns", "power"]),
    "grt": (["wns", "power", "detour"], ["wns", "power", "skew"]),
    "finish": (["wns", "power"], ["wns", "power", "detour"]),
}
_ROUTE_INPUTS = ["wns", "detour"]


def normalise(m, ref):
    out = {}
    if "cell_area" in m:
        out["cell_area"] = m["cell_area"] / ref["cell_area"]
    if "area" in m:
        out["area"] = m["area"] / ref["area"]
    if "wns" in m:
        out["wns"] = m["wns"] / ref["clock_period"]
    if "power" in m:
        out["power"] = m["power"] / ref["power"]
    if "skew" in m:
        out["skew"] = m["skew"] / ref["clock_period"]
    if "congestion" in m:
        out["congestion"] = m["congestion"]
    if "detour" in m:
        out["detour"] = m["detour"]
    return out


def _ridge(X, y, lam=RIDGE):
    A = X.T @ X + lam * np.eye(X.shape[1])
    A[0, 0] -= lam  # do not shrink the intercept
    w = np.linalg.solve(A, X.T @ y)
    resid = y - X @ w
    return w, float(np.sqrt(np.mean(resid ** 2))) if len(y) > 1 else 0.0


def _logistic(X, y, lam=1.0, iters=60):
    w = np.zeros(X.shape[1])
    R = lam * np.eye(X.shape[1])
    R[0, 0] = 1e-6
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + R @ w
        H = X.T @ (X * (p * (1 - p))[:, None]) + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _rows(runs, ref):
    """Per run: knob coding and normalised stage outputs / minutes."""
    rows = []
    for r in runs:
        if r.get("policy") == "default":
            continue
        row = {"kv": knob_vec(r["knobs"]), "stages": {}, "completed": bool(r["completed"]),
               "cost": r.get("cost"), "knobs": r["knobs"]}
        for st in r["stages"]:
            row["stages"][st["stage"]] = {"min": st["minutes"], "ok": st["ok"],
                                          "m": normalise(st["metrics"], ref)}
        rows.append(row)
    return rows


def _design(names, dicts):
    return np.array([[d.get(n, 0.0) for n in names] for d in dicts], dtype=float)


def fit_design(ref, runs, default_run=None):
    rows = _rows(runs, ref)
    model = {"ref": dict(ref), "stages": {}}
    for stage in STAGES:
        if stage == "route":
            continue
        targets, inputs = _SPEC[stage]
        prev_stage = STAGES[STAGES.index(stage) - 1] if stage != "synth" else None
        if stage == "finish":
            prev_stage = "grt"
        have = [r for r in rows if stage in r["stages"] and r["stages"][stage]["ok"]
                and (prev_stage is None or prev_stage in r["stages"])]
        entry = {"targets": {}}
        feats = []
        for r in have:
            prev = {n: r["stages"][prev_stage]["m"][n] for n in inputs
                    if prev_stage and n in r["stages"][prev_stage]["m"]} if prev_stage else {}
            feats.append(features(stage, r["kv"], prev))
        names = sorted({k for f in feats for k in f}, key=lambda s: (s != "1", s))
        X = _design(names, feats)
        entry["names"] = names
        w, sd = _ridge(X, np.log([r["stages"][stage]["min"] for r in have]))
        entry["log_minutes"] = {"w": w.tolist(), "sd": sd}
        for t in targets:
            idx = [i for i, r in enumerate(have) if t in r["stages"][stage]["m"]]
            if len(idx) < 8:
                continue
            w, sd = _ridge(X[idx], np.array([have[i]["stages"][stage]["m"][t] for i in idx]))
            entry["targets"][t] = {"w": w.tolist(), "sd": sd}
        model["stages"][stage] = entry
    # routing: failure and time
    have = [r for r in rows if "route" in r["stages"] and "grt" in r["stages"]]
    feats = [features("route", r["kv"], {n: r["stages"]["grt"]["m"][n] for n in _ROUTE_INPUTS
                                         if n in r["stages"]["grt"]["m"]}) for r in have]
    names = sorted({k for f in feats for k in f}, key=lambda s: (s != "1", s))
    X = _design(names, feats)
    mu, sg = X.mean(0), X.std(0)
    mu[0], sg[0] = 0.0, 1.0
    sg[sg == 0] = 1.0
    failed = np.array([not r["stages"]["route"]["ok"] for r in have], dtype=float)
    route = {"names": names, "mu": mu.tolist(), "sg": sg.tolist(),
             "fail_w": _logistic((X - mu) / sg, failed).tolist()}
    ok = failed == 0
    if ok.sum() >= 8:
        w, sd = _ridge(X[ok], np.log([r["stages"]["route"]["min"] for r, o in zip(have, ok) if o]))
    else:
        w, sd = np.zeros(len(names)), 0.3
    route["log_minutes"] = {"w": np.asarray(w).tolist(), "sd": sd}
    fail_minutes = [r["stages"]["route"]["min"] for r, f in zip(have, failed) if f]
    route["fail_minutes"] = float(np.median(fail_minutes)) if fail_minutes else float(
        2 * ref.get("default_minutes", 20.0))
    model["stages"]["route"] = route
    # reference extras: what the default run showed before routing, and its duration
    if default_run is not None:
        m = {}
        for st in default_run["stages"]:
            if st["stage"] == "route":
                break
            m.update(st["metrics"])
        model["ref"].setdefault("detour", m.get("detour", 1.0))
        model["ref"].setdefault("congestion", m.get("congestion", 1.0))
        model["ref"].setdefault("default_minutes", default_run["minutes"])
    model["ref"].setdefault("detour", 1.0)
    model["ref"].setdefault("default_minutes", 20.0)
    model["n_runs"] = len(rows)
    return model


def crossval(ref, runs, default_run, folds=5, sims=30, seed=0):
    """Held-out fidelity from knobs alone: fit on 4/5, simulate the rest."""
    from .backends.fitted import FittedBackend
    rows = [r for r in runs if r.get("policy") != "default"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    p_fail, act_fail, sim_cost, act_cost, sim_rt, act_rt = [], [], [], [], [], []
    for f in range(folds):
        test = set(order[f::folds].tolist())
        model = fit_design(ref, [r for i, r in enumerate(rows) if i not in test], default_run)
        b = FittedBackend([model], randomize=False)
        b.open(seed + f)
        for i in sorted(test):
            r = rows[i]
            fails, costs, rts = 0, [], []
            for _ in range(sims):
                s, m, ok = b.start(), {}, True
                for stage in STAGES:
                    s, res = b.run_stage(s, stage, {**DEFAULTS, **r["knobs"]})
                    m.update(res.metrics)
                    if stage == "route":
                        rts.append(res.minutes)
                    if not res.ok:
                        ok = False
                        break
                if ok:
                    costs.append(ppa_cost(m, model["ref"]))
                else:
                    fails += 1
            p_fail.append(fails / sims)
            act_fail.append(not r["completed"])
            st = {x["stage"]: x for x in r["stages"]}
            if "route" in st:
                sim_rt.append(float(np.mean(rts)) if rts else np.nan)
                act_rt.append(st["route"]["minutes"])
            if r["completed"] and r.get("cost") is not None and costs:
                sim_cost.append(float(np.mean(costs)))
                act_cost.append(r["cost"])
    return {"failure_auc": round(auc(p_fail, act_fail), 3),
            "finish_rate_actual": round(1 - float(np.mean(act_fail)), 3),
            "finish_rate_simulated": round(1 - float(np.mean(p_fail)), 3),
            "route_minutes_spearman": round(spearman(sim_rt, act_rt), 3),
            "final_cost_spearman": round(spearman(sim_cost, act_cost), 3),
            "final_cost_mean_actual": round(float(np.mean(act_cost)), 3),
            "final_cost_mean_simulated": round(float(np.mean(sim_cost)), 3),
            "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="+", help="name='glob of jsonl logs'")
    ap.add_argument("--out", default="models")
    ap.add_argument("--no-cv", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}
    for arg in a.designs:
        name, pattern = arg.split("=", 1)
        ref, runs = load(*sorted(glob.glob(pattern)))
        default_run = next((r for r in runs if r.get("policy") == "default"), None)
        model = fit_design(ref, runs, default_run)
        model["name"] = name
        json.dump(model, open(os.path.join(a.out, name + ".json"), "w"))
        if not a.no_cv:
            report[name] = crossval(model["ref"], runs, default_run)
            print(name, json.dumps(report[name]), flush=True)
    if report:
        json.dump(report, open(os.path.join(a.out, "fidelity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
_ = KNOBS
