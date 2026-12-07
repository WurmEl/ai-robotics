# AI Robotics Navigation Project

This project investigates how well DQN-based navigation policies generalize to
unseen occupancy-grid environments, and how performance changes when the agent
is restricted from full-map information to local observations. The grids are
discretized occupancy-map abstractions for mobile-robot navigation.

## Research question

> How does restricting a DQN from a global map to a fixed local sensor window
> affect navigation and unseen-map generalization?

The current milestone focuses on reproducible **static** environments. Both
agents use the same `GridWorldEnv`; A* has direct access to the global grid,
while DQN can receive either the full map or a local occupancy window. The
full-map DQN remains the baseline.

## Current status

The implementation and experimental phase is complete. The repository contains
a reproducible static GridWorld, repeated A*, full-map and local-observation
DQN agents, frozen experiment datasets/results, and tests.

Completed:

- reproducible static GridWorld environment and map generation;
- repeated A* reference agent;
- full-map DQN baseline;
- local-observation DQN with relative goal features;
- Local 5x5 versus 7x7 sensor comparison;
- three-seed local comparison and capacity-control diagnostic;
- zero-shot map-size generalization;
- goal-normalization diagnostic;
- zero-clipping navigation-horizon control;
- visited-cell Local 5x5 memory variant;
- multi-seed visited-memory evaluation;
- A*-labeled behavior cloning, evaluation metrics, visualization, and
  reproducibility scripts.

The standard memoryless Local 5x5 model is the primary local baseline.
Visited-cell memory is the final local-policy extension evaluated in this
project. Dynamic obstacles, recurrent memory, and other policy extensions are
future work rather than unfinished parts of the current implementation.

The zero-shot size benchmark used the existing map-normalized relative goal
vector and achieved 81.1%, 72.1%, and 61.9% success on 10x10, 15x15, and
20x20 maps. An evaluation-only training-scale diagnostic reused the same
checkpoints, layouts, and tasks without retraining. It kept the 10x10 result
identical, while improving the larger-map results to 79.7% on 15x15 and
81.5% on 20x20. The training-scale denominator is derived from each
checkpoint's stored training map shape and is clipped to [-1, 1]; the
occupancy window is unchanged. This indicates that much of the earlier
degradation came from relative-goal feature scaling rather than global map
size alone, although clipping affects 17.2% of 15x15 tasks and 23.4% of
20x20 tasks. The prior subset analysis was an initially-unclipped-task
analysis: it selected tasks whose initial goal offsets were within the
training range, but did not yet track clipping over the full trajectory. The
exact per-seed results are stored under `results/goal-normalization/`.

A subsequent inference-only long-horizon benchmark reused the frozen 20x20
layouts and training-scale checkpoints. Success was 81.5% +/- 6.9% for
5-15-step paths, 69.7% +/- 5.1% for 16-20, 63.7% +/- 7.2% for 21-25, and
63.1% +/- 8.0% for 26-30. Full-trajectory clipping increased with route
length, while failure revisits did not become more severe; the main effect
was a larger fraction of episodes entering timeout/loop failures. Results are
stored under `results/path-generalization/`.

A separate 10x10 horizon-control benchmark isolated route horizon from
cross-size goal clipping. A deterministic audit of 10,000 random layouts at
obstacle probability 0.1 found 16-20 paths in 100% of layouts, but 21-25
paths in only 0.87% and 26-30 paths in 0.04%; only 5-15 and 16-20 were
therefore benchmarked without artificially selecting rare layouts. On 500
unseen layouts, training-scale Local 5x5 success was 79.5% +/- 6.1% for
5-15 paths and 70.1% +/- 5.0% for 16-20 paths. Clipping was exactly zero in
every episode. This confirms that performance decreases beyond the training
horizon even when the 10x10 goal representation cannot clip, while detour
groups above 1.2 were too small for strong conclusions. Results are stored
under `results/horizon-control/`.

The visited-memory baseline was then trained separately with the same
10x10/pool50 curriculum and three agent seeds. It adds only a second
robot-centered 5x5 channel marking previously visited cells; the global
visited map is never exposed. Visited memory achieved 83.0% +/- 3.1% on the
normal unseen benchmark and 80.0% +/- 1.0% on 16-20-step horizon-control
tasks, compared with 82.3% +/- 6.2% and 70.1% +/- 5.0% for the existing
memoryless baseline. Horizon-control failure revisits fell from 110.6 to
106.8 on average and failure unique-position ratio rose from 0.086 to 0.117,
indicating fewer severe loops and more exploration before timeout. The
visited models and comparisons are stored under `models/local-visited/` and
`results/local-visited/`.

### Goal normalization

Two goal-vector scales were tested. **Map normalization** divides each
relative coordinate by the current map dimension, so the same absolute
displacement becomes numerically smaller on larger maps. **Training-scale
normalization** uses the training map dimensions for all evaluated maps,
keeping the feature scale consistent with training and clipping values to
`[-1, 1]`.

On the frozen zero-shot benchmark, map normalization achieved 81.1%, 72.1%,
and 61.9% on 10x10, 15x15, and 20x20 maps. Training-scale normalization
achieved 81.1%, 79.7%, and 81.5%. Thus much of the apparent size degradation
was caused by goal-feature distribution shift, although this is not perfect
universal map-size invariance. Because training-scale normalization can clip
larger displacements, the later 10x10 horizon-control benchmark explicitly
verified a zero-clipping setting.

## Final project scope

Completed:

1. Classical A* reference
2. Full-map DQN baseline
3. Local-observation DQN
4. Unseen-map generalization analysis
5. Sensor-window comparison
6. Larger-map zero-shot transfer
7. Navigation-horizon analysis
8. Visited-memory local-policy extension

Future work:

1. Dynamic or moving obstacles
2. Recurrent memory such as DRQN/LSTM
3. Prioritized replay or multi-step returns
4. Improved path efficiency for memory-augmented policies
5. More realistic motion models and continuous environments

## Main experimental results

The headline values below are taken from the frozen CSV summaries under
`results/`. They summarize the final project story rather than every
intermediate ablation.

| Experiment | Success |
|---|---:|
| A* reference | 100% |
| Full-map DQN seed 7 baseline | approximately 61% |
| Local 7x7 seed 7 | 33.4% |
| Local 5x5 seed 7 | 85.6% |
| Local 5x5, three seeds | 82.3% +/- 6.2% |
| Local 7x7, three seeds | 28.9% +/- 16.2% |
| 20x20 Local 5x5, map normalization | 61.9% +/- 8.6% |
| 20x20 Local 5x5, training-scale normalization | 81.5% +/- 6.9% |
| 10x10 horizon, paths 5-15 | 79.5% +/- 6.1% |
| 10x10 horizon, paths 16-20 | 70.1% +/- 5.0% |
| Visited Local 5x5, normal benchmark | 83.0% +/- 3.1% |
| Visited Local 5x5, paths 16-20 | 80.0% +/- 1.0% |

The visited-memory result improved longer-horizon reliability and reduced
timeout/revisit behavior, but successful paths were less efficient. It does
not show that visited memory eliminates partial observability or that the 5x5
window is universally optimal.

## Project structure

```text
src/navigation/
├── env/
│   ├── grid_world.py
│   └── map_generator.py
├── agents/
│   ├── astar_agent.py
│   ├── dqn_agent.py
│   └── observation.py
├── rl/
│   ├── network.py
│   └── replay_buffer.py
├── evaluation/
│   └── metrics.py
└── visualization/
    └── plot_grid.py

scripts/
├── generate_maps.py
├── generate_datasets.py
├── run_astar.py
├── train_dqn.py
├── run_dqn.py
├── evaluate.py
├── run_local_observation_baseline.ps1
├── run_local_multiseed.ps1
├── run_size_generalization.ps1
├── run_goal_normalization.ps1
├── run_path_generalization.ps1
├── run_horizon_control.ps1
├── run_visited_memory.ps1
├── summarize_local_multiseed.py
├── summarize_size_generalization.py
├── summarize_goal_normalization.py
├── summarize_path_generalization.py
├── summarize_horizon_control.py
├── summarize_visited_memory.py
└── summarize_results.py

tests/
├── test_astar.py
├── test_dqn.py
├── test_grid_world.py
├── test_map_generator.py
├── test_metrics.py
└── test_visualization.py
```

## Setup

The project requires Python 3.10–3.14 and
[uv](https://docs.astral.sh/uv/). From the repository root:

```sh
uv sync
```

Run the tests and optional development checks:

```sh
uv run pytest
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy src
```

Standard editable installation is also supported:

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

## Quick start

### Generate maps

```sh
uv run python scripts/generate_maps.py --height 10 --width 12 --maps 20 --seed 7
```

Generate separate, non-overlapping layout datasets for experiments:

```sh
uv run python scripts/generate_datasets.py --height 10 --width 10 --train 50 --validation 100 --test 300 --seed 7
```

The command writes obstacle-only layouts to
`data/train/layouts.pkl`, `data/validation/layouts.pkl`, and
`data/test/layouts.pkl`. The three sets use separate deterministic seeds.

### Run repeated A*

Use `--visualize` to display the map while A* replans after each environment
step:

```sh
uv run python scripts/run_astar.py --height 15 --width 15 --seed 7 --visualize
```

### Train DQN on one fixed map

Start with fixed-map mode to verify that the DQN can learn a simple task:

```sh
uv run python scripts/train_dqn.py --height 5 --width 5 --episodes 300 --obstacle-probability 0.1 --seed 7 --training-mode fixed --max-steps 50 --model-path models/fixed.pt
```

The trainer reports rolling:

- success rate;
- average reward;
- average episode length;
- epsilon.

The generated model is ignored by Git.

### Train DQN on a layout pool

Pool mode samples one layout from a fixed training set and samples a new valid
start/goal pair on that layout for each episode. It also creates a separate
validation layout set and evaluates greedily at each validation interval:

```sh
uv run python scripts/train_dqn.py --height 10 --width 10 --episodes 500 --pool-size 50 --validation-size 100 --seed 7 --training-mode pool --model-path models/pool.pt --log-path results/pool-training.csv --train-layouts-path data/train/pool-layouts.pkl --validation-layouts-path data/validation/pool-layouts.pkl
```

Training writes an episode-level CSV and saves:

- the final model;
- a periodic `-latest.pt` checkpoint;
- the best-validation `-best.pt` checkpoint.

The training CSV includes episode reward, success, steps, collisions, epsilon,
environment steps, elapsed time, and validation success/collision/path-ratio
columns at validation intervals.

For controlled comparisons, separate the random sources:

- `--data-seed` controls generated obstacle layouts;
- `--task-seed` controls fixed start/goal diagnostic tasks;
- `--agent-seed` controls PyTorch initialization, exploration, and replay
  sampling.

The older `--seed` remains a shortcut that supplies all three values when the
specific options are omitted. When `--train-layouts-path` or
`--validation-layouts-path` already exists, it is loaded and never silently
overwritten. Use matching layout paths and task seeds for multi-seed agent
comparisons. Include the agent seed and major settings in model/log filenames
to avoid overwriting experiments.

Replay capacity is configurable with `--replay-capacity`; the default remains
`10000`, while larger experiments can use `50000` or `100000`.

For multi-map development runs, make the training controls explicit:

```sh
uv run python scripts/train_dqn.py --training-mode pool --height 10 --width 10 --episodes 500 --pool-size 50 --validation-size 100 --max-steps 120 --epsilon-decay-steps 100000 --learning-starts 2000 --learn-every 4 --seed 7 --model-path models/pool.pt --log-path results/pool-training.csv
```

`--learning-starts` delays gradient updates until enough transitions are in
the replay buffer. `--learn-every` controls how often updates occur after the
warm-up period. The defaults preserve the earlier behavior; the command above
uses more conservative settings for 10x10 pool experiments.

### Visualize a trained DQN

Replay the first map generated by the same seed:

```sh
uv run python scripts/run_dqn.py --height 5 --width 5 --obstacle-probability 0.1 --seed 7 --map-index 1 --model-path models/fixed.pt
```

To save a final frame instead of opening an animation:

```sh
uv run python scripts/run_dqn.py --height 5 --width 5 --obstacle-probability 0.1 --seed 7 --map-index 1 --model-path models/fixed.pt --save-path results/fixed-map.png
```

### Evaluate a trained DQN

Evaluation uses greedy DQN actions (`explore=False`):

```sh
uv run python scripts/evaluate.py --agent dqn --height 5 --width 5 --episodes 1 --obstacle-probability 0.1 --seed 7 --model-path models/fixed.pt --output results/fixed.csv
```

To compare A* and DQN on the same generated maps:

```sh
uv run python scripts/evaluate.py --agent both --height 10 --width 10 --episodes 20 --seed 11 --model-path models/fixed.pt --output results/evaluation.csv
```

### A*-imitation / behavior cloning

The imitation experiment uses the existing A* planner to label optimal next
actions from the same three-channel full-map observations used by the CNN DQN.
Datasets are compressed `.npz` files containing `observations` with shape
`(N, 3, height, width)` and integer `actions` in the range 0--3, plus task and
source-layout metadata. Keep training and validation layout paths separate, and
do not use the final benchmark layouts for model selection.

Generate expert examples:

```sh
uv run python scripts/generate_imitation_dataset.py --height 10 --width 10 --layouts-path data/train/baseline-d123.pkl --task-seed 21 --tasks-per-layout 20 --min-path-length 2 --output data/train/baseline-d123-imitation.npz
uv run python scripts/generate_imitation_dataset.py --height 10 --width 10 --layouts-path data/validation/baseline-d123.pkl --task-seed 22 --tasks-per-layout 5 --min-path-length 2 --output data/validation/baseline-d123-imitation.npz
```

Train the supervised CNN policy:

```sh
uv run python scripts/train_imitation.py --train-data data/train/baseline-d123-imitation.npz --validation-data data/validation/baseline-d123-imitation.npz --height 10 --width 10 --epochs 30 --batch-size 128 --learning-rate 1e-3 --seed 7 --model-path models/imitation-cnn-seed7.pt --log-path results/imitation-cnn-seed7.csv
```

Evaluate the policy in the same closed-loop environment and metrics used by
A* and DQN:

```sh
uv run python scripts/evaluate.py --agent imitation --network cnn --height 10 --width 10 --episodes 100 --task-seed 23 --layouts-path data/validation/baseline-d123.pkl --model-path models/imitation-cnn-seed7-best.pt --max-steps 120 --output results/imitation-cnn-seed7-validation.csv
```

Summarize an evaluation CSV:

```sh
uv run python scripts/summarize_results.py --input results/evaluation.csv
uv run python scripts/summarize_results.py --input results/evaluation.csv --per-map
```

## Environment and observations

The environment is a 2D NumPy grid:

- `0` = free cell;
- `1` = obstacle.

Actions are:

- `0` = up;
- `1` = down;
- `2` = left;
- `3` = right.

The environment handles movement, collisions, rewards, episode termination,
and the maximum episode length. It does not contain agent-specific or
PyTorch logic.

### A*

A* uses:

- the full current grid;
- the current robot position;
- the goal position;
- Manhattan distance as its heuristic.

The baseline recomputes a path at every environment step. This is redundant
for a static map, but preserves the repeated-planning structure needed for
later dynamic-environment experiments.

### DQN

The DQN supports either a full-map tensor with shape `3 x height x width`
or a local observation plus a two-value relative-goal vector. Full-map
observations contain:

1. obstacle channel;
2. robot-position channel;
3. goal-position channel.

The observation is encoded separately from the environment. A small MLP
flattens this tensor and outputs four Q-values:

```text
Q(up), Q(down), Q(left), Q(right)
```

Full-map CNN checkpoints depend on the global map dimensions. Local-observation
CNN checkpoints use a fixed local input window and can be evaluated on
different global map dimensions when the observation and checkpoint
configuration are compatible.

Training and evaluation accept `--network mlp` or `--network cnn`. The default
is `mlp`. The CNN is intentionally small:

```text
Conv2d(3, 32, 3, padding=1)
ReLU
Conv2d(32, 64, 3, padding=1)
ReLU
Flatten
Linear
ReLU
Linear(4)
```

The default is `--observation full`, preserving existing experiments. Local
mode uses `--observation local --local-window-size 5` or `7` and provides a
robot-centered obstacle window plus a two-value normalized relative-goal
vector. Out-of-map cells are obstacles, and obstacles outside the selected
window are not exposed. Local mode requires `--network cnn`.

The final memoryless Local 5x5 representation is:

```text
1 x 5 x 5 local obstacle occupancy
+ 2-D relative goal vector
```

The visited-memory variant adds one local channel:

```text
Channel 0: 5x5 obstacle occupancy
Channel 1: 5x5 projection of previously visited cells
+ 2-D relative goal vector
```

The visited set is maintained internally by the agent, but only cells inside
the current local window are exposed. The policy never receives a global
obstacle map, global visited map, optimal path, or A* information.

Both observation modes use the same replay buffer, reward,
epsilon schedule, target-network update, and checkpoint interface. Training
and evaluation also support `--double-dqn` and `--dueling`. Double DQN changes
only target selection; dueling is available for CNNs and uses separate value
and advantage heads. A checkpoint records its network, observation mode,
local-window size, Double DQN, and dueling settings. Older checkpoints default
missing observation metadata to full-map mode.

## Training modes

### `fixed`

One map is generated once and reused for every episode:

```sh
uv run python scripts/train_dqn.py --training-mode fixed --height 5 --width 5 --episodes 300 --seed 7 --model-path models/fixed.pt
```

Use this mode first to verify that the DQN implementation can learn at all.

### `random`

A new valid map is generated for every episode. This remains the default and
preserves the original training behavior:

```sh
uv run python scripts/train_dqn.py --training-mode random --height 10 --width 10 --episodes 500 --seed 7 --model-path models/random.pt
```

This is substantially harder because the agent must learn navigation and
generalization at the same time.

### Comparing MLP and CNN on the same experiment

The controlled CNN comparison keeps the MLP baseline settings unchanged:

```sh
uv run python scripts/train_dqn.py --height 10 --width 10 --episodes 1000 --pool-size 50 --validation-size 100 --obstacle-probability 0.1 --min-path-length 2 --seed 7 --network cnn --training-mode pool --max-steps 120 --epsilon-decay-steps 100000 --learning-starts 2000 --learn-every 4 --validation-interval 100 --checkpoint-interval 100 --model-path models/cnn-pool-seed7.pt --log-path results/cnn-pool-seed7-training.csv --train-layouts-path data/train/cnn-pool-seed7-layouts.pkl --validation-layouts-path data/validation/cnn-pool-seed7-layouts.pkl
```

Use the same command with `--network mlp` and different output filenames for
the MLP baseline. This comparison asks whether spatial convolutions improve
unseen 10x10-map generalization; it is not intended to make DQN outperform
A*.

The four controlled CNN variants are selected as follows:

```sh
# vanilla CNN
uv run python scripts/train_dqn.py --network cnn ...

# Double DQN
uv run python scripts/train_dqn.py --network cnn --double-dqn ...

# Dueling CNN
uv run python scripts/train_dqn.py --network cnn --dueling ...

# Double + Dueling CNN
uv run python scripts/train_dqn.py --network cnn --double-dqn --dueling ...
```

### Optional curriculum and potential-based shaping

The sparse reward remains the default. For a controlled curriculum experiment,
enable both options explicitly:

```sh
uv run python scripts/train_dqn.py --height 10 --width 10 --episodes 1000 --pool-size 50 --validation-size 100 --seed 7 --network cnn --training-mode pool --curriculum --reward-shaping --shaping-alpha 0.1 --shaping-gamma 0.99 --max-steps 120 --epsilon-decay-steps 100000 --learning-starts 2000 --learn-every 4 --model-path models/cnn-curriculum.pt --log-path results/cnn-curriculum-training.csv
```

Curriculum stages use progressively longer start/goal paths and obstacle
probabilities. The shaping term is the potential-based Manhattan-distance
signal
`alpha * (gamma * Phi(next_state) - Phi(state))`, where
`Phi(state) = -ManhattanDistance(robot, goal)`. Evaluation continues to use
the normal environment reward. Training logs include base reward, shaped
training reward, curriculum stage, and fixed greedy seen/unseen diagnostics.

## Evaluation metrics

Evaluation CSV files include:

- stable `map_id`;
- seed and map dimensions;
- obstacle probability;
- BFS optimal path length;
- agent;
- success;
- collisions;
- steps;
- path length;
- episode runtime;
- mean decision time;
- cumulative reward;
- revisit count;
- unique positions visited;
- unique-position ratio.

The same generated maps are used for A* and DQN when `--agent both` is
selected. Training episodes and training runtime are reported by the training
command separately rather than being mixed with per-episode inference time.

To evaluate a saved held-out layout set, use `--layouts-path`. Set
`--task-seed` to reproduce the same start/goal tasks used by a training
validation run:

```sh
uv run python scripts/evaluate.py --agent both --height 10 --width 10 --episodes 100 --seed 8 --task-seed 9 --max-steps 120 --model-path models/pool-best.pt --layouts-path data/validation/layouts.pkl --output results/validation.csv
```

## Reproducing the final experiments

The final experiment runners use frozen datasets and skip valid existing
outputs. The main entry points are:

```text
run_local_observation_baseline.ps1
run_local_multiseed.ps1
run_size_generalization.ps1
run_goal_normalization.ps1
run_horizon_control.ps1
run_visited_memory.ps1
```

Their summaries are produced by the corresponding
`summarize_*.py` scripts in `scripts/`. The important frozen result families
are `results/local-baseline/`, `results/local-visited/`,
`results/size-generalization/`, `results/goal-normalization/`,
`results/path-generalization/`, and `results/horizon-control/`.

## Limitations

- Environments are discrete static occupancy grids.
- Movement is limited to four discrete actions.
- Experiments mainly use obstacle probability 0.1.
- Local perception is simulated rather than produced by real sensors.
- The relative goal direction is directly available to the agent.
- Visited memory assumes localization sufficient to track visited grid cells.
- Dynamic obstacles are not evaluated.
- Results should not be interpreted as direct real-robot performance.
