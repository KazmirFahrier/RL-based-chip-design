# RL for chip design: cost-aware flow tuning

Stage-wise tuning of an RTL-to-GDS flow, framed as an MDP.

**Research question.** Given a small RISC-V core and a fixed compute budget,
can an RL agent that watches intermediate-stage metrics and decides what to
set next, when to roll back and when to abort reach better post-route PPA
than early-stopping hyperparameter search and than transfer of a good static
configuration?

## Status (2026-12-01)

| Piece | State |
|---|---|
| MDP environment, budget accounting | working, tested |
| Baselines: random, threshold abort, successive halving, TPE, prior + local search | working, tested, equally tuned |
| PPO with action masking (numpy) | working, gradient-checked |
| Surrogate backend | working; synthetic, development only |
| Real flow: OpenROAD-flow-scripts in Docker | **working**: gcd/sky130hd runs end to end through the backend |
| Run logger and go/no-go analysis | working |
| Real-flow data | 101 Ibex runs plus 97 each on riscv32i, aes and jpeg (PACE ICE), analysed below |
| Simulators fitted to the real runs; leave-one-design-out comparison | done, results below (mixed) |
| Agent and baselines on the real flow | **done**: 60 sessions, 4 designs x 5 methods x 3 seeds, results below |

Short answer so far: on the real flow the learned agent did not beat the
baselines. It was best on one design, close to best on one and near zero on
two. The most dependable method was the transfer baseline (a configuration
carried over from the other designs, early abort, local search).

## The MDP

- **Episode**: one session = one design and one budget in compute-minutes.
- **Stages**: synth, floorplan, place, cts, grt (global route), route
  (detailed route), finish.
- **State**: current stage, latest metrics (cell area, core area, WNS,
  placement congestion, clock skew, global-route detour), knobs chosen so
  far, remaining budget, best result so far.
- **Actions**: a knob setting for the next stage, `ABORT` (drop the run, start
  another), `ROLLBACK` (discard the last stage and choose again; limited).
- **Reward**: improvement of the session's best DRC-clean result when a run
  finishes, as a fraction of the default flow's cost. Rewards sum to the
  session score. Compute cost enters through the hard budget.
- **Cost**: `0.5·area/area_ref + 0.5·power/power_ref +
  10·setup_violation/clock_period`; a run with DRC errors does not count.

Knobs are nine ORFS variables (`flowtune/knobs.py`), all confirmed to exist in
the image's `flow/scripts/variables.yaml`.

## Run it

Python 3.10+ and numpy. matplotlib and pytest are optional.

```bash
python3 -m pytest -q                                   # 18 tests
python3 -m flowtune.train --iters 400                  # about a minute
python3 -m flowtune.tune_baselines                     # equal tuning for baselines
python3 -m flowtune.evaluate --seeds 50 --policy results/ppo.npz \
        --baseline-params results/baseline_params.json
```

### The real flow

Needs Docker and the image `openroad/orfs:latest` (linux/amd64, 6.8 GB on
disk; on Apple Silicon it runs under emulation). Designs and platforms come
from the image; outputs go to `orfs_work/`.

```bash
# one default run on a tiny design, prints every metric found
python3 -m flowtune.backends.orfs --platform sky130hd --design gcd --clock-period 1.1

# log runs on Ibex (first call also records the default flow as reference)
python3 -m flowtune.collect --backend orfs --platform sky130hd --design ibex \
    --clock-period 8.0 --reference results/ref_ibex_sky130hd.json \
    --n 6 --out logs/ibex_sky130hd.jsonl

# cost structure and how well early metrics predict the final result
python3 -m flowtune.analyze logs/ibex_sky130hd.jsonl

# or all of it: N random-knob runs, then the analysis into results/ibex_analysis.txt
bash scripts/ibex_batch.sh 4
```

A stage that exceeds `--timeout-minutes` is stopped and counts as a failed run.

Stop a collection: `pkill -f flowtune.collect; docker ps -q --filter ancestor=openroad/orfs:latest | xargs docker kill`

Compute cost is wall-clock minutes, so a sleeping laptop corrupts it; the
collection is started under `caffeinate -i`, but closing the lid still sleeps.

## Real-flow measurements so far

Ibex on sky130hd, 8 ns clock. The cost of the default flow is 1.339 (it
misses setup timing by 0.27 ns, which the cost function penalises).

Stage minutes for the default flow:

| Machine | synth | floorplan | place | cts | grt | route | finish | total |
|---|---|---|---|---|---|---|---|---|
| PACE ICE, 8 cores, native x86 | 1.1 | 0.5 | 0.6 | 0.5 | 0.9 | 14.6 | 0.5 | 18.7 |
| MacBook M4, emulated (from tool logs) | 1.7 | 1.5 | 1.3 | 1.6 | 2.2 | 35.5 | 1.0 | 44.7 |

Detailed routing is 78% of the run on the cluster and 79% on the Mac.
Everything observable before it costs 3.6 minutes on the cluster.

### 101 runs on the cluster (2026-11-27/28)

One default run and 100 random-knob runs, 8 cores each, with a 30-minute
limit per stage (4 earlier runs had a 60-minute limit). Full output:
`results/ice_analysis.txt`; raw logs: `logs/ibex_ice_*.jsonl`.

| Question | Answer on this log |
|---|---|
| Runs that finished | 34 of 101; the other 67 all hit the limit in detailed routing |
| Share of compute in detailed routing + finish | 84% |
| Share of compute spent on runs that failed | 76% (2,352 of 3,085 minutes) |
| Runs better than the default (cost 1.339) | 9; best 1.146 |
| Rank correlation, pre-route proxy vs final cost (34 finished runs) | 0.87 after placement, 0.93 after global routing |
| Global-route detour as a predictor of failure (AUC) | 0.975 |
| Abort every run with detour above 1.49 | 50 runs aborted, all 50 would have failed; 49% of compute saved; no better-than-default run lost |

Both premises hold on this design: the last stage dominates the cost, and
what is visible before it predicts the outcome.

**The catch.** Most of that predictability comes from two knobs that are
fixed before the flow starts:

| Setting | Finished |
|---|---|
| Routability-driven placement off | 0 of 49 |
| Routability-driven placement on | 34 of 52 |
| on, utilization 40 / 45 / 50 | 32 of 36 |
| on, utilization 55 / 60 | 2 of 16 |

- With routability on, detour still predicts failure (AUC 0.91; a threshold
  of 1.36 aborts 21 runs, 16 of them doomed, and saves 45% of compute without
  losing a better-than-default run).
- Inside the safe region (routability on, utilization at most 50) only 4 of
  36 runs fail and detour is a weak predictor (AUC 0.66). There is little
  left for an abort policy to save.
- So on Ibex a tuner that knows two static rules gets most of the benefit.
  That is the transfer baseline again. An adaptive agent has to earn its keep
  where those rules are not known in advance: a new design, a new clock
  target or a new platform, where the safe region sits somewhere else.
  Whether it does move between designs is the next thing to measure.

Caveats: one design, one platform; "failed" means "not routed within 30
minutes", and one earlier 60%-utilization run did finish in 48; thresholds
were chosen on the same data they are scored on; the placement-congestion
estimate is a much weaker signal than detour (AUC 0.62).

On the Mac (emulated, CPU shared with other containers) five runs were
logged in `logs/ibex_sky130hd.jsonl`; their timings are not comparable.

gcd is too small to be useful (routing is about a third of a 47-second run).

### Cross-design experiment (2026-11-29/30)

Does what was learned on Ibex carry over? 97 runs each on riscv32i, aes and
jpeg at their own clocks (one default plus 96 random-knob runs), on the same
cluster. The utilization knob is applied relative to each design's own
default, and each stage is limited to twice that design's default total run
time. Full output: `results/cross_design.txt`; logs: `logs/ice_<design>_*.jsonl`.

```bash
cd ~/rl-chip && bash scripts/ice_step3.sh          # on the cluster; or name a subset: aes jpeg
python3 -m flowtune.compare ibex='logs/ibex_ice_*.jsonl' riscv32i='logs/ice_riscv32i_*.jsonl' \
    aes='logs/ice_aes_*.jsonl' jpeg='logs/ice_jpeg_*.jsonl'
```

| Design | Default min | Default cost | Best cost | Finished | Routability off | Routability on | Compute on failed runs |
|---|---|---|---|---|---|---|---|
| ibex | 18.7 | 1.339 | 1.146 | 34 of 101 | 0 of 49 | 34 of 52 | 76% |
| riscv32i | 5.2 | 2.014 | 0.920 | 46 of 97 | 12 of 44 | 34 of 53 | 62% |
| aes | 18.6 | 1.433 | 1.274 | 37 of 97 | 4 of 44 | 33 of 53 | 73% |
| jpeg | 22.5 | 1.650 | 0.878 | 61 of 97 | 8 of 44 | 53 of 53 | 59% |

Finished runs with routability on, by utilization relative to the design's default:

| Design | -10 | -5 | default | +5 | +10 |
|---|---|---|---|---|---|
| ibex | 16/16 | 10/12 | 6/8 | 1/8 | 1/8 |
| riscv32i | 7/8 | 4/10 | 12/15 | 4/8 | 7/12 |
| aes | 8/8 | 7/10 | 10/15 | 4/8 | 4/12 |
| jpeg | 8/8 | 10/10 | 15/15 | 8/8 | 12/12 |

What transfers from Ibex and what does not:

- **"Keep routability-driven placement on" transfers.** Off finishes 0 to 27%
  of runs on every design.
- **The utilization limit does not.** Ibex collapses above its default; jpeg
  finishes every run at every utilization, and its five best runs are all at
  +10. Restricting jpeg to the Ibex safe region gives a best cost of 0.963
  against 0.878 without the restriction (about 10% worse). On riscv32i the
  gap is 0.950 against 0.920.
- **The detour abort threshold does not transfer as a fixed number.** The
  largest detour among Ibex's finished runs is 1.40. Applied elsewhere it
  aborts 43 riscv32i runs (40 doomed) and 25 jpeg runs (all doomed), but all
  97 aes runs, including the 37 that finished: detour in the aes default run
  is already 1.94.
- **Within a design, detour still ranks failures well** (AUC 0.89 to 0.98).
  The signal is informative everywhere; its scale is design-specific.

Reading: static rules copied from one design are brittle, and the early
signal needs per-design calibration. That is the opening for a policy that
carries prior knowledge and recalibrates within a design's budget. The
opponents are successive halving and TPE (adaptive, no prior) and the
transfer baseline with a design-normalised threshold.

Caveats: cells hold 7 to 16 runs; riscv32i's stage limit is only 10 minutes,
so some of its failures are plain timeouts; one sample per configuration;
"failed" means "not finished within the stage limit".

A fourth batch, Ibex with the clock forced from 8.0 to 7.0 ns, confirmed the
clock override works (default WNS -1.57 ns against -0.27 ns) but is too slow
to be useful: the default run takes 109 minutes, and only 22 runs were logged
(`logs/ice_ibex7_*.jsonl`). A milder target with a capped limit would be the
way to repeat it.

## Leave-one-design-out comparison (simulators fitted to the real runs)

The real logs are used twice. First, `flowtune/fit.py` fits a small simulator
per design from its ~100 runs (ridge regressions per stage, a logistic model
for routing failure). Held-out fidelity, 5-fold, predicting from knobs alone:

| Design | Failure AUC | Finish rate real / simulated | Route-time rank corr. | Final-cost rank corr. |
|---|---|---|---|---|
| ibex | 0.96 | 0.33 / 0.32 | 0.67 | 0.80 |
| riscv32i | 0.91 | 0.47 / 0.42 | 0.79 | 0.87 |
| aes | 0.94 | 0.38 / 0.43 | 0.78 | 0.58 |
| jpeg | 1.00 | 0.63 / 0.59 | 0.93 | 0.97 |

Second, `flowtune/lodo.py` holds out each design in turn. The agent's policy,
every baseline's hyperparameters and the transfer baselines' static
configuration are all learned on the other three designs (with randomised
perturbations). Then every method gets the same budget on the unseen design:
8 times its default run time. 200 sessions per method; the agent is trained
three times independently and its score is averaged over those runs.

Median improvement over the default flow:

| Held-out design | Best cold-start (random / halving / TPE / abort rule) | Best transfer baseline | Agent (PPO) | Oracle static start |
|---|---|---|---|---|
| ibex | 0.0% | 5.7% | 3.6% | 13.0% |
| riscv32i | 43.1% | 45.3% | 53.7% | 57.1% |
| aes | 1.7% | 4.8% | 5.3% | 13.8% |
| jpeg | 37.7% | 39.4% | 43.5% | 48.9% |

Agent against the strongest baseline on that design, paired over sessions:

| Held-out design | Strongest baseline | Mean difference (95% CI) | Agent wins |
|---|---|---|---|
| ibex | prior + abort + local search | -2.8 points (-3.7 to -1.8) | 37% |
| riscv32i | prior + local search | +7.1 points (+6.0 to +8.1) | 86% |
| aes | prior + local search | +0.4 points (-0.3 to +1.2) | 57% |
| jpeg | prior + abort + local search | +3.7 points (+3.1 to +4.3) | 76% |

Reading, with the caveats that matter:

- The agent beats every baseline on two unseen designs, ties on one and loses
  on one. That is a mixed result, not a win.
- Prior knowledge is what counts at this budget: cold-start search barely
  beats the default on ibex and aes, where most random configurations fail.
- The agent is unstable across training runs on the hard designs. Its median
  per training run is 10.1%, 0.0%, 0.0% on ibex and 7.9%, 0.0%, 4.9% on aes,
  against 56%, 53%, 54% on riscv32i. One ibex run beats every baseline; two
  learn nothing useful. Fixing that (longer training, model selection on the
  training designs) is the obvious next step.
- "Oracle static start" is the transfer baseline started from the held-out
  design's own best static configuration, which no method could know. The gap
  to it is the headroom left.
- All of this is on simulators with about 100 runs behind each, independent
  noise and main effects plus a few interactions. Real flows are deterministic
  for a fixed configuration; the simulators are not. The real-flow check below
  is what decides.

```bash
python3 -m flowtune.fit ibex='logs/ibex_ice_*.jsonl' riscv32i='logs/ice_riscv32i_*.jsonl' \
    aes='logs/ice_aes_*.jsonl' jpeg='logs/ice_jpeg_*.jsonl' --out models
python3 -m flowtune.lodo --models models/ibex.json models/riscv32i.json models/aes.json models/jpeg.json \
    --iters 600 --agent-seeds 3 --out results/lodo          # about 15 minutes on 2 cores
```

## Real-flow comparison (2026-11-30/12-01)

`flowtune/realrun.py` runs one budgeted session of one method on the real
flow, using only settings learned without that design (baseline parameters,
prior configuration, agent weights). `scripts/ice_step4.sh` submits 5 methods
x 3 seeds per design; the agent uses a different independently trained policy
per seed. Budget: 8x the design's default run time in wall-clock minutes
(riscv32i 41 min, ibex and aes 149 min, jpeg 180 min), 8 threads. 60 sessions,
no crashes. Tabulate with `python3 -m flowtune.realsummary 'logs/real_*.jsonl'`
(output in `results/real_flow.txt`).

Improvement of the session's best PPA cost over the default flow, mean of 3
seeds, per-seed values in brackets:

| Method | riscv32i | ibex | aes | jpeg | mean of 4 |
|---|---|---|---|---|---|
| prior + abort + local search (transfer) | **46.2** [43.6, 46.2, 48.9] | 9.2 [9.2, 9.2, 9.2] | 3.0 [0.0, 0.6, 8.4] | 38.6 [34.8, 39.8, 41.2] | **24.3** |
| successive halving | 18.3 [0.0, 30.2, 24.7] | 8.2 [0.0, 7.4, 17.1] | 3.7 [4.8, 5.4, 0.8] | **46.1** [44.3, 46.7, 47.3] | 19.1 |
| threshold abort | 34.6 [39.5, 39.6, 24.7] | **10.7** [8.4, 6.8, 17.1] | 2.3 [0.6, 5.4, 0.8] | 24.8 [44.3, 26.7, 3.3] | 18.1 |
| PPO agent | 2.3 [6.9, 0.0, 0.0] | 2.6 [7.9, 0.0, 0.0] | **7.5** [9.3, 3.9, 9.3] | 43.0 [43.3, 40.0, 45.5] | 13.9 |
| TPE | 0.0 [0, 0, 0] | 2.8 [8.4, 0, 0] | 0.2 [0.6, 0, 0] | 14.8 [44.3, 0, 0] | 4.5 |

What this shows:

- **The agent does not win.** It is first on aes, second on jpeg, and near
  zero on riscv32i and ibex. Four of its twelve sessions found nothing better
  than the default.
- **Why it fails where it fails.** On riscv32i all three policies chose
  utilization +5/+10 with routability-driven placement on. The fitted
  simulator predicts those routes finish in 7.5-9.8 min; on the real flow they
  hit the 10.3 min stage limit, and the agent did not abort them. Replaying
  the policies in the simulator reproduces the same choices, so this is
  simulator error next to the time limit, not a harness bug. On ibex two of
  three policies abandoned almost every run before routing (22-39 placements,
  1-2 routes); the third found the safe region and finished 8 runs. This is
  the same training-run instability the simulator study showed.
- **Transfer is the most dependable.** It finishes most of what it starts
  (4-8 of 6-10 runs) and has the best mean, but it is not best everywhere:
  on jpeg the carried-over low-utilization region is not where the best
  results are, as the cross-design data predicted.
- **TPE is last or next to last on every design**: with 5-7 full-length attempts in the
  budget and most random configurations failing, it rarely gets a second
  good sample.

How well the simulators predicted this (simulator mean vs real mean, 5
methods): rank correlation 0.8 on ibex, 0.9 on aes, 0.7 on jpeg, 0.3 on
riscv32i. The simulators ranked the agent first on three designs; in reality
it was first on one. They were most wrong where success or failure is decided
by a run time close to the stage limit.

Caveats: 3 seeds per cell, so differences of a few points are not
established (compare the per-seed spreads). The stage limit is a wall-clock
cut-off on a shared cluster, so node load affects which runs "fail"; several
sessions shared one node. One platform (sky130hd), four designs, one cost
function. The agent was trained on simulators fitted to about 100 runs per
design.

## The hand-written surrogate

`backends/surrogate.py` is a synthetic flow with no data behind it. It is kept
for unit tests and quick checks of the code path (`flowtune.train`,
`flowtune.tune_baselines`, `flowtune.evaluate`; outputs in `results/`). Its
numbers say nothing about real designs.

## Next steps

1. Fix the simulator where it was wrong: model run time near the stage limit
   with noise, refit including the 60 real sessions' stage logs, and check
   that the refitted simulator reproduces the real ranking before training
   on it again.
2. Make the agent reliable: start it from the transfer prior instead of from
   scratch, select among training runs by their score on the training
   designs, train on more designs. More seeds on the real flow for the two
   leading baselines.
3. Pin the image to a digest instead of `latest`.
4. ORFS is deterministic for fixed inputs, so run-to-run noise has to be
   created deliberately to measure variance.
5. Report total CPU-hours including the logged runs and training.
6. ICE is an instructional cluster; ask the course staff or PACE before
   scaling further. A faculty-sponsored research allocation is the proper
   home for larger evaluation runs.

## Layout

```
flowtune/
  knobs.py           stages, knobs, per-stage configurations
  costs.py           final PPA cost and intermediate proxy cost
  session.py         budget + best-so-far accounting shared by all methods
  env.py             the MDP (Gymnasium API; gymnasium optional)
  baselines.py       random, threshold abort, successive halving, TPE, prior + local search
  tune_baselines.py  grid search of baseline hyperparameters
  ppo.py             masked PPO in numpy
  train.py           train on the surrogate
  evaluate.py        equal-budget comparison, CSV + plot
  collect.py         log runs to JSONL (surrogate or real flow)
  analyze.py         cost structure, early-metric predictiveness, abort-rule savings
  compare.py         do rules learned on one design transfer to another?
  fit.py             fit a per-design simulator from real run logs
  lodo.py            leave-one-design-out comparison on the fitted simulators
  realrun.py         one budgeted session of one method on the real flow
  realsummary.py     tabulate real-flow sessions
  backends/
    surrogate.py     synthetic flow for development
    fitted.py        replays a simulator fitted to real runs
    orfs.py          OpenROAD-flow-scripts backend
scripts/orfs_make.sh   runs ORFS make inside Docker
scripts/ibex_batch.sh  logs a batch of Ibex runs, then analyses them (Docker)
scripts/orfs_make_apptainer.sh, ice_*.sbatch, ice_step*.sh   the same on a Slurm cluster with Apptainer
tests/test_core.py
results/              trained weights, summaries, plots
logs/                 run logs
orfs_work/            ORFS outputs (large; safe to delete)
```
