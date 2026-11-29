# RL for chip design: cost-aware flow tuning

Stage-wise tuning of an RTL-to-GDS flow, framed as an MDP.

**Research question.** Given a small RISC-V core and a fixed compute budget,
can an RL agent that watches intermediate-stage metrics and decides what to
set next, when to roll back and when to abort reach better post-route PPA
than early-stopping hyperparameter search and than transfer of a good static
configuration?

## Status (2026-11-28)

| Piece | State |
|---|---|
| MDP environment, budget accounting | working, tested |
| Baselines: random, threshold abort, successive halving, TPE, prior + local search | working, tested, equally tuned |
| PPO with action masking (numpy) | working, gradient-checked |
| Surrogate backend | working; synthetic, development only |
| Real flow: OpenROAD-flow-scripts in Docker | **working**: gcd/sky130hd runs end to end through the backend |
| Run logger and go/no-go analysis | working |
| Ibex/sky130hd data | 101 runs on PACE ICE, analysed below |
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
python3 -m pytest -q                                   # 16 tests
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

### Cross-design experiment (prepared, not yet run)

Does the safe region move between designs? Four batches of 96 runs each:
riscv32i, aes and jpeg at their own clocks, and Ibex with the clock forced
from 8.0 to 7.0 ns. The utilization knob is applied relative to each
design's own default (knob 50 = the design's default), and each stage is
limited to twice the default flow's total time.

```bash
cd ~/rl-chip && bash scripts/ice_step3.sh          # on the cluster; or name a subset: aes jpeg
python3 -m flowtune.compare ibex='logs/ibex_ice_*.jsonl' riscv32i='logs/ice_riscv32i_*.jsonl' \
    aes='logs/ice_aes_*.jsonl' jpeg='logs/ice_jpeg_*.jsonl' ibex7='logs/ice_ibex7_*.jsonl'
```

`compare` prints, per design, the finish rate by routability setting and
utilization offset and how well detour predicts failure; then for every pair
it applies the source design's static safe region and its detour threshold to
the target design. The clock override and relative utilization were checked
on gcd with the real flow; the batch scripts themselves have not run yet.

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

1. Measure whether the safe region moves between designs: about 100 runs
   each on riscv32i, aes and jpeg (sky130hd) and on Ibex at a tighter clock.
   If the same two static rules work everywhere, adaptivity has little to
   offer here and the project should say so.
2. Add the two obvious opponents to the real-flow comparison: the transfer
   baseline (static prior + local search) and a detour-threshold abort rule.
3. Fit the surrogate to the 101-run log so pre-training is grounded.
4. Pin the image to a digest instead of `latest`.
5. ORFS is deterministic for fixed inputs, so run-to-run noise has to be
   created deliberately to measure variance.
6. Evaluate with 5 seeds, median and IQR, total CPU-hours including training.
7. ICE is an instructional cluster; ask the course staff or PACE before
   scaling past course-project-sized batches.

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
