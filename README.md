# RL for chip design: cost-aware flow tuning

Stage-wise tuning of an RTL-to-GDS flow, framed as an MDP.

**Research question.** Given a small RISC-V core and a fixed compute budget,
can an RL agent that watches intermediate-stage metrics and decides what to
set next, when to roll back and when to abort reach better post-route PPA
than early-stopping hyperparameter search and than transfer of a good static
configuration?

## Status (2026-11-27)

| Piece | State |
|---|---|
| MDP environment, budget accounting | working, tested |
| Baselines: random, threshold abort, successive halving, TPE, prior + local search | working, tested, equally tuned |
| PPO with action masking (numpy) | working, gradient-checked |
| Surrogate backend | working; synthetic, development only |
| Real flow: OpenROAD-flow-scripts in Docker | **working**: gcd/sky130hd runs end to end through the backend |
| Run logger and go/no-go analysis | working |
| Ibex/sky130hd data | default run plus 4 random runs on PACE ICE, 2 on the Mac; larger batch pending |
| RL agent on the real flow | not started (needs the run log first) |

No research result exists yet. Surrogate numbers are a plumbing check.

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
python3 -m pytest -q                                   # 14 tests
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

Random-knob runs completed on the cluster (first batch, 2026-11-27):

| Utilization | Other changes | Detour (worst 1%) | Route min | Cost |
|---|---|---|---|---|
| 50 (default) | none | 1.25 | 14.6 | 1.339 |
| 60 | density add-on 0.15, CTS 40/200 | 1.40 | 48.1 | 1.351 |
| 40 | CTS 20/100 | 1.21 | 11.3 | 1.417 |
| 40 | CTS 10/50 | 1.18 | 9.7 | 1.921 |
| 40 | aspect 1.5, timing-driven off, CTS 10/100 | 1.32 | 15.4 | 2.521 |

What this does and does not say (5 runs, one design):

- Global-route detour ranks detailed-routing time perfectly across these five
  runs. That is the signal an abort decision needs, but five points is an
  anecdote, not a result.
- No random configuration beat the default. The default is a strong baseline
  on this design, and lower utilization buys nothing because the cost is
  dominated by the timing penalty.
- 8 further runs hit the 60-minute stage limit and were lost to a crash in
  the timeout handling (fixed; timeouts are now logged as failed runs and
  their processes are killed). So about two thirds of random configurations
  did not finish detailed routing in an hour.
- On the Mac, one random run failed after 180 minutes of routing and one
  finished in 105 minutes at cost 2.40; those timings are inflated by
  emulation and by other containers sharing the CPU.

gcd is too small to be useful (routing is about a third of a 47-second run).

## Plumbing check on the surrogate

50 held-out synthetic designs, 120 compute-minutes each, improvement over the
default flow. Baseline hyperparameters were grid-searched on 40 separate
tuning designs.

| Method | Median | IQR |
|---|---|---|
| random search | 8.4% | 3.6 – 12.9% |
| threshold abort | 8.4% | 3.6 – 12.9% |
| successive halving | 10.2% | 5.3 – 13.1% |
| TPE | 10.6% | 7.1 – 14.7% |
| prior static config + local search | 11.2% | 6.5 – 15.6% |
| PPO (trained on 3,200 other designs) | 15.3% | 14.2 – 19.9% |

Paired over 200 designs, PPO beats the transfer baseline (prior static config
+ local search) by 4.4 points on average (95% bootstrap CI 3.9 – 5.0) and
wins on 87% of designs. Against cold-start TPE the gap is 7.1 points.

What this does and does not show:

1. A good part of PPO's lead over cold-start methods is prior knowledge: the
   transfer baseline, which is simply handed the best static configuration
   from earlier designs, closes over a third of the gap to TPE. It is the
   baseline to beat.
2. The surrogate is hand-written. None of this is evidence about real designs.
3. PPO's training sessions are not charged against its budget.

## Next steps

1. Rerun the cluster batch (`scripts/ice_step2.sh`, 96 runs, 30-minute stage
   limit) and read `python3 -m flowtune.analyze logs/ibex_ice_*.jsonl`.
   Go/no-go: do pre-route metrics (detour, congestion, slack) predict
   detailed-routing time, failure and final cost across ~100 runs?
2. Reconsider the objective. With the default already near the best cost, the
   useful claim may be "same PPA for much less compute" (abort doomed runs)
   more than "better PPA". Tighter clock targets or a second design would
   show whether there is PPA headroom at all.
3. Pin the image to a digest instead of `latest`.
4. ORFS is deterministic for fixed inputs, so run-to-run noise has to be
   created deliberately to measure variance.
5. Fit the surrogate to the log, pre-train there, fine-tune on the real flow;
   also try offline RL on the log.
6. Evaluate on held-out designs (riscv32i, aes, jpeg on sky130hd; picorv32
   and ibex on nangate45), 5 seeds, median and IQR, total CPU-hours including
   training, against tuned TPE, successive halving and the transfer baseline.
7. ICE is an instructional cluster; ask the course staff or PACE before
   scaling past a course-project-sized batch.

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
  analyze.py         cost structure and early-metric predictiveness
  backends/
    surrogate.py     synthetic flow for development
    orfs.py          OpenROAD-flow-scripts backend
scripts/orfs_make.sh   runs ORFS make inside Docker
scripts/ibex_batch.sh  logs a batch of Ibex runs, then analyses them (Docker)
scripts/orfs_make_apptainer.sh, ice_*.sbatch, ice_step*.sh   the same on a Slurm cluster with Apptainer
tests/test_core.py
results/              trained weights, summaries, plots
logs/                 run logs
orfs_work/            ORFS outputs (large; safe to delete)
```
