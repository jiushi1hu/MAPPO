# Five-reservoir MAPPO

Daily operation of the WDD, BHT, XLD, XJB and THR cascade using a specialized
feed-forward HARL implementation. The objective combines hydropower generation
with a soft ecological-flow penalty. Water balance, storage envelopes, outlet
capacities are hard physical constraints. Final storage is free within the
operating bounds; initial/final inventories and net depletion are reported
without an equality target or pass/fail test.

## Run

Use the `harl` Conda environment for training on the development machine.
It provides PyTorch and Gym. On a fresh machine, activate a compatible Python
environment and install the dependencies declared in `setup.py`:

```bash
python -m pip install -e .
```

Validate data, episode windows and observations without training:

```bash
conda run --no-capture-output -n harl python -B examples/train_cascade.py --check-data-only
```

Train MAPPO and save the inputs for plotting.

```bash
conda run --no-capture-output -n harl python -B examples/train_cascade.py \
  --episodes 300 --seeds 1 2 3 --gamma 0.995 --eval-interval 1 --diagnostics \
  --episode-log runs/mappo/episodes.jsonl --no-plot
```

The episode budget applies to each seed.
With `--no-plot`, the run still writes its requested JSONL and CSV data. Omit
that flag to render figures when an episode log or plot stem is supplied.
`--plot-output STEM` sets the PNG filename stem and `--plot-python PATH`
selects the interpreter for automatic rendering. Existing outputs are exclusive.

By default results stay in memory. Add a fresh `--episode-log` path to retain
JSONL summaries, per-seed daily CSVs and final inference checkpoints containing the
actor, critic and ValueNorm. Use `--no-save-checkpoints` to omit checkpoints or
`--checkpoint-interval N` to also save every N updates.

With `--flow-normalization forecast_zscore`, each source reservoir's issued
incremental-inflow forecast uses the mean and population standard deviation of its
training-date forecasts. A constant training forecast uses a scale of 1 m³/s.
The downstream actor receives the same standardized source value. The baseline
uses observed-inflow training statistics; release_capacity uses outlet capacity.

`--observation-normalization original` is the default and uses the configured
flow normalization and multiplier. With `--observation-normalization bounded`,
all 22 Hybrid features lie in [0, 1] except the seasonal sine and cosine in
[-1, 1]. This mode supplies its own flow scaling. Each reservoir's issued forecast
reference is its training maximum. Its available-inflow reference is the peak
training incremental inflow plus the preceding reservoir's discharge capacity
(zero upstream capacity for WDD). Both references have a 1 m³/s floor.
Flows up to the reference map linearly to [0, 0.9]. A smooth increasing tail
uses the remaining range for larger flows. The previous realized action maps
[0, 1] to [0.1, 0.9], with monotonic tails for corrections outside the interval.
Reset encodes the initial realized action of zero as 0.1.

Bounded episode and evaluation records include `feature_normalization` formulas
and references and `observation_clipping` counts and rates by reservoir and feature.
The denominator is the number of executed decision days. Only final hard clipping
counts. Smooth tail encodings and extra critic reads do not increment counts.

Successful periodic evaluation windows and final held-out evaluations record
`annual_metrics` in source-year order, including undiscounted returns, generation,
spill, service deficits and storage endpoints. Episode discounted returns keep
the training gamma across year boundaries.

## Data, observations and physical model

Inputs are in `data/cascade_reservoir_new/`. Actual historical daily external
inflows cover 1965–2024. BHT/XLD/XJB/THR columns are incremental interval inflows;
upstream executed release is added by the physical cascade. Releases propagate
upstream to downstream within one daily transition, with zero routing delay.

`five_reservoir_daily_level_bounds_1965_2024.csv` supplies the permitted next-state
storage and level for each action date. Its row for date t constrains the state
after action t; no extra date shift is applied. Previous executed bounds constrain
the current state, including across source-year joins.

Hard daily water-level ramps are configured under `daily_level_ramp_limits` in
`cascade_reservoir.yaml`. WDD/BHT/XLD/XJB use constant absolute limits of
1/2/3/4 m per day. THR uses 0.6 m/day in the dry months and 2.0 m/day in June--
September; its August--October refill rise limit is 3.0 m/day while downward
movement keeps the dry/flood seasonal limit. The current level plus/minus the
applicable rise/fall band is intersected with daily and operating level/storage
bounds before release dispatch. A disjoint intersection aborts the transition
with structured conflict evidence. Executed levels are checked again after mass
balance; storage and water levels are never clipped after execution.

Every decision, including the last day, uses the same physical release mapping.
There is no prescribed final water level, reserve-window override, terminal
projection, seasonal refill budget or terminal-deviation reward. Storage is
always calculated from executed flows. Episode boundaries still stop value
bootstrapping; this is independent of reservoir inventory requirements.

Actor observations use one fixed 22-feature layout for all five reservoirs. The
first 13 local features are normalized current water level; actual total inflow
(external or incremental inflow plus the previous day's executed upstream
release) divided by release capacity; the supplied issued next-seven-day mean
incremental inflow forecast, standardized using training-year actual-inflow
statistics; seasonal sine and cosine; next-day maximum and minimum permitted
water levels; the previous requested normalized action; current storage ratio;
remaining regulation-capacity ratio; previous actual total release, turbine
release and power, each divided by its capacity. The next three features are the
immediate upstream reservoir's water level, actual release and issued forecast; WDD uses
`[0, 0, 0]`. The next two are the immediate downstream reservoir's water level
and remaining regulation-capacity ratio; THR uses `[0, 1]`. Features 19–21 are
total storage divided by combined normal storage, total realized power divided by
total installed capacity, and a flood-season indicator equal to 1 from June 1
through September 30 and 0 otherwise. Feature 22 is the known guaranteed MW divided by installed MW.

Forecasts are read from the supplied file, including at nonconsecutive held-out
year joins; they are not recomputed from future actual inflows. The centralized
critic receives the five observations concatenated in WDD/BHT/XLD/XJB/THR order,
for 110 input features. Version 4 checkpoints record this actor and critic
layout. Replay of earlier checkpoints requires the source revision that saved
them.

For categorical action k among K commands:

```text
u = k / (K - 1)
release = feasible_low + u * (feasible_high - feasible_low)
```

Feasible release intervals enforce storage bounds, daily level-ramp limits,
outlet capacities and downstream compatibility. Physically forced intervals
are masked in the actor loss. The default
100-command grid can be changed with `--action-bins`.

`feasibility_mode` in `cascade_reservoir.yaml` selects how downstream
compatibility enters the interval, and `--feasibility-mode` overrides it per run:

- `backward` (default, original): each reservoir's interval is propagated
  upstream from the downstream storage envelope before any release is chosen, so
  one joint command vector is feasible for the whole cascade.
- `forward_local` (ablation): the propagation pass is disabled. Each reservoir is
  bounded only by its own storage interval, capacity and level ramps, and the
  upstream release still becomes the next reservoir's inflow. A reservoir whose
  interval is empty raises `InfeasibleCascade` with per-reservoir conflict
  evidence; nothing is clipped, relaxed, or rounded to stay feasible.

Both modes record `forced_interval`, `empty_interval`,
`release_interval_fraction` and `feasibility_mode` on every transition, and
episode and evaluation records carry forced/empty counts, infeasible-interval
rates, mass-balance residuals and level trajectories.

The paired ablation runs both modes with the same seeds and settings:

```bash
python -B examples/run_feasibility_ablation.py --episodes 60 --seeds 1 2 3
```

It writes `ablation_report.md` and `ablation_summary.json` under
`runs/feasibility_ablation/`.

Generation uses turbine flow, installed capacity and net head. The default
`storage_sensitivity` head model depends on mean start/end forebay elevation and
supplied slope/offset assumptions; this is a sensitivity model. `--head-model
fixed` selects typical constant heads.

## Ecological flow, guaranteed output, navigation flow and rewards

`reservoir_service_requirements.csv` supplies only `ecological_flow_m3s`, in
WDD/BHT/XLD/XJB/THR order. The requirement applies to total reservoir release,
including turbine flow and spill, on every active day. Zero thresholds are
inactive. `--ecological-flow-scale` scales reference CSV values and records the
effective thresholds and input hash. Ecological compliance is a soft objective;
it does not replace commands or impose a hard release floor.

```text
relative_output_deficit_i = max(guaranteed_MW_i - executed_MW_i, 0) / guaranteed_MW_i
relative_flow_deficit_i = max(threshold_i - release_i, 0) / threshold_i
local_i = power_i / installed_capacity_i
          - ecological_flow_weight * relative_flow_deficit_i
          - guaranteed_output_weight * relative_output_deficit_i
global = sum(power_i) / sum(installed_capacity_i)
         - navigation_flow_weight * sum(relative_navigation_deficit_i)
mixed_i = 0.5 * local_i + 0.5 * global
system = 0.5 * sum(local_i) + 0.5 * global
```

`guaranteed-output.csv` supplies one daily mean power requirement in MW per reservoir ID. Deficit energy in MWh equals the power shortfall times the timestep in hours.

`navigation-flow.csv` maps `reservoir_idx` to a daily minimum total release in m³/s. Navigation uses the same relative deficit formula as ecological flow, with its own threshold and weight. Daily navigation deficit volume equals the flow shortfall times 86,400 seconds. Each service counts violations separately over its active reservoir-days.

The deficit is zero for inactive thresholds and tolerance-filtered for numerical
roundoff. Local penalties use each reservoir's own relative deficit. The global
term subtracts the sum of navigation deficits across enabled reservoirs and enters system accounting once. The legacy
team metric is normalized total generation minus the sum of separately weighted mean relative deficits
over each service’s active reservoir set. It remains separate from the learning
reward and from the sum of mixed rewards. `--no-reward-penalties` selects a
generation-only objective while all service violation counts remain observable.

## MAPPO training

The main settings are in `harl/configs/algos_cfgs/mappo_cascade.yaml` and physical
settings in `harl/configs/envs_cfgs/cascade_reservoir.yaml`. Defaults are six
process-parallel episodes per update, 1,825 daily transitions per episode,
300 episodes per seed, gamma 0.995, GAE lambda 0.95 and ten actor/critic epochs. Each epoch shuffles the 10,950 joint transitions into six minibatches of 1,825. Each actor minibatch includes all five reservoir rows per transition.
The default performs 50 updates per seed. Each source year contributes 365
dispatch steps. February 28 is followed by March 1, with storage carried forward.
The five-year evaluation ends on December 31 of the fifth selected year.

MAPPO uses one shared actor and optimizer. Each reservoir provides a local
observation with the same feature layout. The centralized critic receives all
five observations (110 features) and predicts five mixed returns by default. GAE uses each reservoir's mixed reward and matching value channel. Advantages are normalized per reservoir over days and rollout lanes before pooling observations for the shared actor update. In this mode `active_rows` uses each reservoir's own controllable rows. Select `--critic_mode global` to train on the scalar system return. The third mode,
`algo.critic_mode: shared_v_per_a` (or `--critic_mode shared_v_per_a`), fits the same scalar
critic to system-return targets. Each reservoir computes its own TD residual from its
mixed reward and the shared system value. Its GAE trace and advantage normalization
are per reservoir. PPO pools all five sets of actor samples into the shared policy update.

The actor uses a clipped PPO objective based on the ratio of its current action
probability to the probability saved during collection. Forced actions have zero
policy and entropy weight. The loss takes the mean over all rollout rows.

Actor and critic MLPs use hidden widths `[64, 128, 256, 256]`, ReLU, hidden
LayerNorm, categorical action distributions, Adam and gradient clipping. GAE and
actor advantages use rollout ValueNorm statistics. The normalizer updates once
from full-rollout critic targets after actor training and stays fixed through
critic epochs. Training uses CPU execution.

## Sampling, evaluation and plots

Five source years are held out by default: 1998, 1999, 1970, 1997 and 2006.
Training windows contain training years only. Coverage-balanced sampling reduces
unequal year-day exposure; `--window-sampling uniform` restores uniform draws.
Storage carries across source-year boundaries within each episode.

Periodic evaluation runs at round zero and after every policy update. All seeds
use the same 1,825-day median-inflow sequence selected from the training years.
Each evaluation starts in a fresh environment with the same initial storage and
executes the current policy deterministically. Model parameters, optimizers, and
training RNG state are preserved.
Final held-out evaluation uses an ordered representative-year sequence and the
same episode horizon. Physical infeasibility is reported explicitly; failed
windows remain failures, with no completed aggregate substituted from survivors.

MAPPO emits standardized evaluation metrics including system return,
`hydropower_generation_TWh`, ecological violation and compliance rates,
ecological deficit volume, signed per-reservoir and net `storage_change_m3`,
depletion, `final_level_m`, forced-actor rate and infeasible-interval rate.
These fields describe policy performance; they are never substituted into actor
rewards or GAE targets. Completed evaluations also carry the initial, final and
change storage trajectory.

## Generate the figures

Use `--figures-only` with a fresh output stem to save the PNGs and the held-out
`ecological_violations.csv` and `ecological_normal.csv` beside them. Both CSVs
combine records across evaluated seeds.

```bash
run_dir="runs/mappo_$(date +%Y%m%d_%H%M%S)"
conda run --no-capture-output -n harl python -B examples/train_cascade.py \
  --seeds 1 2 3 --episodes 300 \
  --figures-only --plot-output "$run_dir/curves" \
  --plot-python /opt/anaconda3/bin/python
```

### Render saved runs

The plotting commands read completed logs and their held-out daily CSVs using
headless Matplotlib. On the development machine, use Conda `base` for this step,
since it has Matplotlib.

```bash
conda run --no-capture-output -n base python -B examples/plot_cascade.py \
  --episode-log runs/mappo/episodes.jsonl \
  --output-dir runs/ecological_figures --trajectory-seed 1
```

| File | Contents |
| --- | --- |
| `learning.png` | Evaluator system return by round. The line uses the mean over available seeds, with a sample SD band where at least two seeds have results. |
| `ecological_violation_rate.png` | Recorded periodic evaluator ecological-flow violation rates by round. |
| `trajectories.png` | End-of-day water level, effective permitted bounds, and executed total release for each reservoir. Vertical lines mark source-year joins, and release panels shade June–September. |

Use `--categories learning`, `--categories ecological_violation_rate`, or
`--categories trajectories` for individual
figures. `--trajectory-seed` defaults to the first configured seed. The
trajectory category uses the saved daily CSVs. System return is the learning objective for scalar-critic runs.

## Held-out ecological-flow violations

Each row of `ecological_violations.csv` records one reward-defined violation. A violation
is unavoidable when the dispatcher's maximum effective release falls short
beyond the reward tolerance. Otherwise it is avoidable given the same day's
conditions. A forced interval has one attainable release. The console shows
counts, rates per active requirement day, and deficit volumes by reservoir and
classification for each seed.

`ecological_normal.csv` uses the same columns for reservoir-days with zero
reward-defined deficit. Zero thresholds identify inactive requirements.

## Daily-change diagnostics

With a run output path and without `--figures-only`, held-out evaluation also
writes per-seed daily changes, level-change statistics, and ramp-conflict CSVs. The daily CSV keeps the
original level, release and change columns and adds both effective permitted
level bounds. The first daily difference is empty. Subsequent differences
continue through the source-year joins.

## Diagnostics and replay

The console shows concise per-seed progress by default. Add `--verbose-console`
to print full configuration and JSON diagnostics. This flag changes console
output only. Episode logs, trajectory files and checkpoints retain their full contents.

`--diagnostics` records parameter changes, entropy/KL, surrogate changes and
Monte Carlo/GAE fit on collected trajectories. `--trajectory-diagnostics` requires
an episode log and records physical dispatch, ecological deficits, reward
components, frozen values, GAE and policy masks per reservoir/day/lane. Global,
system and legacy scalar rewards repeat across five CSV rows; count each once
per day/lane when reconstructing totals.

For future runs, retain both per-seed final checkpoints and collection traces with
`--episode-log runs/EXPERIMENT.jsonl --save-checkpoints --trajectory-diagnostics`.
These are opt-in output flags; they do not change the policy or dispatch.
Checkpoints go to `runs/EXPERIMENT_seed<seed>_checkpoints/update_<update>.pt`;
trajectory rows go to `runs/EXPERIMENT_seed<seed>_trajectory.csv`. Optionally add
`--checkpoint-interval N` to also save every N completed updates; the default
of zero saves only the final completed update.

The default `--action-distribution categorical` learns one logit per bin.
With `--action-distribution ordered_gaussian`, the actor learns a center and
width in bin units and assigns bin `k` the logit `-0.5 * ((k - μ) / σ)²`.
Both heads sample discrete bins during collection and use argmax during
deterministic evaluation. Use `--checkpoint-interval 1 --save-checkpoints`
with a fresh episode-log path to retain every post-update inference policy.
With `--diagnostics`, mean and maximum absolute mode jumps compare the two
policies on the same active rollout observations. Checkpoint replay traces
record day-to-day command and realized release changes per reservoir, storage
change since reset, and cumulative observed ecological deficit volume.

Trajectory `update` identifies the optimization batch. Its probabilities and
entropy come from the frozen **collection** policy, identified separately by
`collection_policy_update` (one less than `update`) and
`probability_source=collection_before_update`. Checkpoints are labeled
`policy_stage=post_update`; checkpoint replay uses
`probability_source=checkpoint_post_update` and argmax selection. A checkpoint
after update N belongs to the following collection batch, not batch N.

Both traces include argmax index/probability, ecological threshold, minimum
compliant index/probability, and `compliant_action_probability_mass`. Compliance
uses the realized same-day feasible bounds and the reward's numerical tolerance;
it is conditional on current upstream releases, not information supplied to the
actor. An unattainable requirement has a blank minimum and zero compliant mass.
Unavailable requirements leave ecological diagnostics blank. Zero requirements
admit every command. Forced intervals use their actual executed release for all
commands. Training rows leave synthetic effective probability/log-probability
placeholders blank, while retaining genuine sampled-command likelihoods and
policy entropy; exclude `forced_action=1` rows from controllable-action statistics.

For a completed run with `training.jsonl` and its training trajectory CSVs,
print forced visits and feasible release widths by seed and reservoir:

```bash
python -B -m analysis.training_control_authority runs/mappo_seed123_20261124_155924
```

Each forced visit includes its source date, episode, step, and the constraints
matching the release endpoints. The width percentiles use m³/s. Relative widths
use each reservoir's total outlet capacity. The ecological columns show the
percentage of visits with an active requirement where all, some, or none of
the action bins could meet it, given that day's executed upstream release.

```bash
python -B examples/replay_cascade_checkpoint.py \
  --checkpoint runs/EXPERIMENT_seed1_checkpoints/update_000050.pt \
  --source-years 2007 2008 2009 2010 2011 --output runs/EXPERIMENT_replay.csv
```

`--override-action DAY RESERVOIR INDEX` changes one command; later commands react
through the saved policy. Replay preserves the saved horizon, physical and data
hashes, forecast layout and physical dispatch semantics. Checkpoints saved with an
earlier source revision require that revision for replay. It reports generation, ecological
deficits, learning returns, spill and final storage without fitting models.

`analysis/dispatch_diagnostics/` reconstructs frozen trajectories and tests
same-state ecological release alternatives through the full cascade. Grid and
continuous witnesses retain physical bounds and the other sampled commands. These are separate same-day
comparisons, not an executable multi-day intervention or evidence of optimality.

## Source map

| Path | Responsibility |
| --- | --- |
| `examples/train_cascade.py` | CLI, configuration and split validation |
| `examples/plot_cascade.py` | Generate figures from MAPPO results |
| `examples/train_cascade_parallel.py` | Seed runs, logging and evaluation |
| `harl/runners/` | Full-episode collection and MAPPO updates |
| `harl/algorithms/`, `harl/models/`, `harl/common/` | PPO, critics, networks, buffers and ValueNorm |
| `harl/envs/cascade_reservoir/data_loader.py` | Historical data, forecasts and ecological inputs |
| `harl/envs/cascade_reservoir/reservoir_physics.py` | Water balance, generation and hard feasibility |
| `harl/envs/cascade_reservoir/level_ramp.py` | Hard daily level-ramp bounds and conflict CSV evidence |
| `harl/envs/cascade_reservoir/reward.py` | Ecological rewards and episode accounting |
| `harl/envs/cascade_reservoir/evaluation.py`, `periodic_evaluation.py` | Evaluation and violation counts |
| `harl/envs/cascade_reservoir/checkpoint.py` | Provenance-checked inference replay |
| `analysis/dispatch_diagnostics/` | Ecological dispatch evidence and reports |
