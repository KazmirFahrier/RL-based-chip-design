import numpy as np
import pytest

from flowtune.backends import SurrogateBackend
from flowtune.baselines import random_search, successive_halving, threshold_abort
from flowtune.costs import ppa_cost
from flowtune.env import ABORT, N_ACTIONS, OBS_DIM, ROLLBACK, FlowTuneEnv
from flowtune.knobs import DEFAULTS, STAGE_CONFIGS, STAGES, default_config
from flowtune.ppo import PPOAgent
from flowtune.session import Session


def test_default_flow_scores_about_one():
    costs = []
    for seed in range(20):
        s = Session(SurrogateBackend(), 1e9, seed)
        run = s.new_run()
        while run.alive:
            s.advance(run, default_config(run.stage))
        if run.cost is not None:
            costs.append(run.cost / s.ref_cost)
    assert len(costs) >= 15
    assert 0.9 < np.median(costs) < 1.1


def test_ppa_cost_rejects_drc():
    ref = {"area": 1.0, "power": 1.0, "wns": 0.0, "clock_period": 10.0}
    assert ppa_cost({"area": 1, "power": 1, "wns": 0, "drc": 3}, ref) is None
    assert ppa_cost({"area": 1, "power": 1, "wns": 0, "drc": 0}, ref) == pytest.approx(1.0)
    assert ppa_cost({"area": 1, "power": 1, "wns": -1, "drc": 0}, ref) == pytest.approx(2.0)


@pytest.mark.parametrize("fn", [random_search, threshold_abort, successive_halving])
def test_baselines_respect_budget(fn):
    s = Session(SurrogateBackend(), 60.0, seed=1)
    fn(s, np.random.default_rng(0))
    assert s.exhausted and s.used == pytest.approx(60.0)
    assert s.improvement >= 0.0
    assert all(t <= 60.0 for t, _ in s.curve)


def test_env_random_rollout_invariants():
    env = FlowTuneEnv(SurrogateBackend(), 60.0)
    rng = np.random.default_rng(0)
    for seed in range(5):
        obs, info = env.reset(seed=seed)
        total, done, steps = 0.0, False, 0
        while not done:
            mask = info["action_mask"]
            assert obs.shape == (OBS_DIM,) and mask.shape == (N_ACTIONS,) and mask.any()
            a = int(rng.choice(np.flatnonzero(mask)))
            obs, r, done, _, info = env.step(a)
            assert r >= 0.0
            total += r
            steps += 1
            assert steps < 5000
        # sum of rewards is exactly the session score
        assert total == pytest.approx(env.session.improvement)
        assert env.session.used <= 60.0 + 1e-9


def test_rollback_restores_stage_and_knobs():
    env = FlowTuneEnv(SurrogateBackend(), 500.0)
    env.reset(seed=3)
    env.step(0)                       # synth
    env.step(0)                       # floorplan with config 0
    assert env.run.stage == "place"
    area0 = env.run.metrics["area"]
    assert env.action_mask()[ROLLBACK]
    env.step(ROLLBACK)
    assert env.run.stage == "floorplan"
    assert "CORE_UTILIZATION" not in env.run.knobs and "area" not in env.run.metrics
    env.step(len(STAGE_CONFIGS["floorplan"]) - 1)   # highest utilization
    assert env.run.metrics["area"] < area0
    used = env.session.used
    env.step(ABORT)
    assert env.run.stage == "synth" and env.session.used == used


def test_no_abort_or_rollback_before_first_stage():
    env = FlowTuneEnv(SurrogateBackend(), 60.0)
    _, info = env.reset(seed=0)
    assert not info["action_mask"][ABORT] and not info["action_mask"][ROLLBACK]
    assert info["action_mask"].sum() == len(STAGE_CONFIGS[STAGES[0]])


def test_same_seed_same_design():
    a, b = SurrogateBackend().open(11), SurrogateBackend().open(11)
    assert a == b and a != SurrogateBackend().open(12)
    assert set(DEFAULTS) == {k for s in STAGES for k in default_config(s)}


def test_ppo_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    agent = PPOAgent(6, 5, hidden=8, seed=0)
    x = rng.normal(size=(4, 6))
    dout = rng.normal(size=(4, 5))
    grads = agent.pi.backward(dout) if agent.pi.forward(x) is not None else None
    W = agent.pi.W[0]
    eps = 1e-6
    W[1, 2] += eps
    up = (agent.pi.forward(x) * dout).sum()
    W[1, 2] -= 2 * eps
    down = (agent.pi.forward(x) * dout).sum()
    W[1, 2] += eps
    assert grads[0][1, 2] == pytest.approx((up - down) / (2 * eps), rel=1e-4)


def test_ppo_update_runs():
    env = FlowTuneEnv(SurrogateBackend(), 40.0)
    agent = PPOAgent(OBS_DIM, N_ACTIONS, seed=0)
    trajs = [agent.collect(env, s)[0] for s in range(3)]
    agent.update(trajs)
    assert all(np.isfinite(p).all() for p in agent.pi.params + agent.vf.params)


def test_tpe_respects_budget_and_learns():
    from flowtune.baselines import tpe
    vals = []
    for seed in range(8):
        s = Session(SurrogateBackend(), 120.0, seed=seed)
        tpe(s, np.random.default_rng(seed))
        assert s.exhausted and s.used == pytest.approx(120.0)
        vals.append(s.improvement)
    assert np.mean(vals) > 0.05


def test_collect_and_analyze(tmp_path):
    from flowtune.analyze import analyze, load, spearman
    from flowtune.collect import one_run
    import json
    b = SurrogateBackend()
    ref = b.open(0)
    rng = np.random.default_rng(0)
    path = tmp_path / "log.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps({"ref": ref}) + "\n")
        for _ in range(40):
            f.write(json.dumps(one_run(b, ref, rng)) + "\n")
    ref2, runs = load(path)
    out = analyze(ref2, runs)
    assert out["runs"] == 40 and 0 < out["completed"] <= 40
    assert abs(sum(out["stage_share"].values()) - 1.0) < 0.01
    assert out["stage_share"]["route"] > 0.3
    assert spearman([1, 2, 3, 4], [2, 4, 6, 9]) == pytest.approx(1.0)


def test_prior_local_search_uses_given_config_first():
    from flowtune.baselines import prior_local_search
    from flowtune.knobs import DEFAULTS as D
    s = Session(SurrogateBackend(), 60.0, seed=2)
    prior_local_search(s, np.random.default_rng(0), flat=dict(D))
    assert s.exhausted and s.n_runs >= 2


def test_auc_and_abort_analysis():
    from flowtune.analyze import abort_analysis, auc
    from flowtune.collect import one_run
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0 and auc([1, 2], [1, 1]) != auc([1, 2], [1, 1])
    b = SurrogateBackend()
    ref = b.open(1)
    rng = np.random.default_rng(1)
    runs = [one_run(b, ref, rng) for _ in range(60)]
    out = abort_analysis(ref, runs, "detour")
    assert out["n"] > 30 and len(out["threshold_rules"]) == 5
    assert -1.0 <= out["spearman_vs_route_minutes"] <= 1.0


def test_compare_runs_on_two_logs(tmp_path, capsys):
    import json
    from flowtune.collect import one_run
    from flowtune.compare import main
    for name, seed in (("a", 3), ("b", 8)):
        b = SurrogateBackend()
        ref = b.open(seed)
        rng = np.random.default_rng(seed)
        with open(tmp_path / f"{name}_0.jsonl", "w") as f:
            f.write(json.dumps({"ref": ref}) + "\n")
            for _ in range(40):
                f.write(json.dumps(one_run(b, ref, rng)) + "\n")
    main([f"a={tmp_path}/a_*.jsonl", f"b={tmp_path}/b_*.jsonl"])
    out = capsys.readouterr().out
    assert "learned on a, applied to b" in out and "safe_region_finished_inside" in out


def _surrogate_runs(seed, n=70):
    from flowtune.collect import one_run
    b = SurrogateBackend()
    ref = b.open(seed)
    rng = np.random.default_rng(seed)
    runs = [one_run(b, ref, rng) for _ in range(n)]
    default = one_run(b, ref, rng, "default")
    return ref, runs + [default], default


def test_fit_and_fitted_backend_roundtrip():
    from flowtune.backends.fitted import FittedBackend
    from flowtune.fit import fit_design
    ref, runs, default = _surrogate_runs(4)
    model = fit_design(ref, runs, default)
    model["name"] = "toy"
    assert model["ref"]["default_minutes"] > 0 and "route" in model["stages"]
    s = Session(FittedBackend([model]), 0.0, seed=1, budget_factor=6.0)
    assert s.budget == pytest.approx(6.0 * model["ref"]["default_minutes"])
    random_search(s, np.random.default_rng(0))
    assert s.exhausted and s.n_runs >= 3 and s.improvement >= 0.0
    env = FlowTuneEnv(FittedBackend([model], randomize=True), budget_factor=4.0)
    obs, info = env.reset(seed=2)
    assert obs.shape == (OBS_DIM,) and info["action_mask"].any()


def test_abort_baselines_run_on_fitted():
    from flowtune.backends.fitted import FittedBackend
    from flowtune.baselines import prior_abort_local
    from flowtune.fit import fit_design
    ref, runs, default = _surrogate_runs(5)
    model = fit_design(ref, runs, default)
    for fn in (threshold_abort, prior_abort_local, successive_halving):
        s = Session(FittedBackend([model]), 0.0, seed=3, budget_factor=5.0)
        fn(s, np.random.default_rng(1))
        assert s.exhausted
