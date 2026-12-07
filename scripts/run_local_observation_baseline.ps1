param(
    [int]$LocalWindowSize = 7,
    [int]$AgentSeed = 7,
    [ValidateSet("standard", "pooled")]
    [string]$LocalArchitecture = "standard",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$Height = 10
$Width = 10
$Episodes = 2000
$PoolSize = 50
$ValidationSize = 100
$ObstacleProbability = 0.1
$DataSeed = 123
$TaskSeed = 123
$TestTaskSeed = 1001
$MaxSteps = 120
$ReplayCapacity = 50000
$LearningRate = "1e-3"
$EpsilonDecaySteps = 100000
$LearningStarts = 2000
$LearnEvery = 4
$StageEpisodes = "500,500,500,500"

$TrainLayouts = "data/train/pool50-d123.pkl"
$ValidationLayouts = "data/validation/baseline-d123.pkl"
$TestLayouts = "data/final-benchmark/test/layouts.pkl"
$ModelDir = "models/local-baseline"
$ResultsDir = "results/local-baseline"

if ($LocalWindowSize -le 0 -or $LocalWindowSize % 2 -eq 0) {
    throw "LocalWindowSize must be a positive odd integer."
}
if (-not (Test-Path -LiteralPath $TestLayouts)) {
    throw "Frozen benchmark layouts are missing: $TestLayouts"
}

New-Item -ItemType Directory -Force -Path $ModelDir, $ResultsDir | Out-Null

function Check-Exit([string]$Name) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

function Validate-Layouts([string]$Path, [int]$ExpectedCount) {
    $code = @'
import pickle, sys
from pathlib import Path
path = Path(sys.argv[1])
expected = int(sys.argv[2])
height = int(sys.argv[3])
width = int(sys.argv[4])
with path.open("rb") as f:
    layouts = pickle.load(f)
if len(layouts) != expected or any(tuple(grid.shape) != (height, width) for grid in layouts):
    raise SystemExit(f"{path} does not contain exactly {expected} {height}x{width} layouts")
obstacle_rate = sum(int(grid.sum()) for grid in layouts) / sum(grid.size for grid in layouts)
print(f"{path}: layouts={len(layouts)} shape=({height}, {width}) obstacle_rate={obstacle_rate:.4f}")
'@
    $code | & uv run python - $Path $ExpectedCount $Height $Width
    Check-Exit "Layout validation: $Path"
}

function Validate-Checkpoint(
    [string]$Path,
    [string]$Observation,
    [int]$Window,
    [string]$Architecture
) {
    $code = @'
import sys, torch
checkpoint = torch.load(sys.argv[1], map_location="cpu")
if checkpoint.get("network") != "cnn":
    raise SystemExit(f"{sys.argv[1]} is not a CNN checkpoint")
if checkpoint.get("observation_mode", "full") != sys.argv[2]:
    raise SystemExit(f"{sys.argv[1]} has an incompatible observation mode")
if int(checkpoint.get("local_window_size", 7)) != int(sys.argv[3]):
    raise SystemExit(f"{sys.argv[1]} has an incompatible local window size")
if checkpoint.get("local_architecture", "standard") != sys.argv[4]:
    raise SystemExit(f"{sys.argv[1]} has an incompatible local architecture")
'@
    $code | & uv run python - $Path $Observation $Window $Architecture
    Check-Exit "Checkpoint validation: $Path"
}

Validate-Layouts $TrainLayouts $PoolSize
Validate-Layouts $ValidationLayouts $ValidationSize
Validate-Layouts $TestLayouts 500

$commonTrain = @(
    "scripts/train_dqn.py",
    "--network", "cnn",
    "--training-mode", "pool",
    "--height", "$Height",
    "--width", "$Width",
    "--episodes", "$Episodes",
    "--pool-size", "$PoolSize",
    "--validation-size", "$ValidationSize",
    "--obstacle-probability", "$ObstacleProbability",
    "--min-path-length", "2",
    "--curriculum",
    "--stage-episodes", $StageEpisodes,
    "--reward-shaping",
    "--shaping-alpha", "0.1",
    "--shaping-gamma", "0.99",
    "--max-steps", "$MaxSteps",
    "--replay-capacity", "$ReplayCapacity",
    "--learning-rate", $LearningRate,
    "--epsilon-decay-steps", "$EpsilonDecaySteps",
    "--learning-starts", "$LearningStarts",
    "--learn-every", "$LearnEvery",
    "--validation-interval", "100",
    "--checkpoint-interval", "100",
    "--data-seed", "$DataSeed",
    "--agent-seed", "$AgentSeed",
    "--local-architecture", $LocalArchitecture,
    "--task-seed", "$TaskSeed",
    "--train-layouts-path", $TrainLayouts,
    "--validation-layouts-path", $ValidationLayouts
)

$configs = @(
    @{
        Name = "local$LocalWindowSize$(if ($LocalArchitecture -eq 'pooled') { '-pooled' })-cnn-seed$AgentSeed"
        Observation = "local"
        Window = "$LocalWindowSize"
    }
)
if ($AgentSeed -eq 7 -and $LocalArchitecture -eq "standard") {
    $configs = @(
        @{ Name = "full-cnn-seed7"; Observation = "full"; Window = $null },
        $configs[0]
    )
}

foreach ($config in $configs) {
    $model = "$ModelDir/$($config.Name).pt"
    $best = "$ModelDir/$($config.Name)-best.pt"
    $trainingLog = "$ResultsDir/$($config.Name)-training.csv"
    if (-not $Force -and (Test-Path -LiteralPath $best)) {
        Write-Host "Skipping existing checkpoint: $best"
    }
    else {
        $arguments = @($commonTrain)
        $arguments += @("--observation", $config.Observation)
        if ($null -ne $config.Window) {
            $arguments += @("--local-window-size", $config.Window)
        }
        $arguments += @("--model-path", $model, "--log-path", $trainingLog)
        & uv run python @arguments
        Check-Exit "Training $($config.Name)"
    }

    $evaluation = "$ResultsDir/$($config.Name)-test.csv"
    if (-not $Force -and (Test-Path -LiteralPath $evaluation)) {
        Write-Host "Skipping existing evaluation: $evaluation"
    }
    else {
        $arguments = @(
            "scripts/evaluate.py", "--agent", "dqn", "--network", "cnn",
            "--observation", $config.Observation,
            "--local-architecture", $LocalArchitecture,
            "--height", "$Height", "--width", "$Width",
            "--episodes", "500", "--obstacle-probability", "$ObstacleProbability",
            "--data-seed", "$DataSeed", "--agent-seed", "$AgentSeed",
            "--task-seed", "$TestTaskSeed", "--layouts-path", $TestLayouts,
            "--model-path", $best, "--max-steps", "$MaxSteps",
            "--output", $evaluation
        )
        if ($null -ne $config.Window) {
            $arguments += @("--local-window-size", $config.Window)
        }
        & uv run python @arguments
        Check-Exit "Evaluation $($config.Name)"
    }
}

$architectureSuffix = if ($LocalArchitecture -eq "pooled") { "-pooled" } else { "" }
$requestedLocalName = "local$LocalWindowSize$architectureSuffix-cnn-seed$AgentSeed"
$requestedLocalBest = "$ModelDir/$requestedLocalName-best.pt"
$requestedLocalTraining = "$ResultsDir/$requestedLocalName-training.csv"
$requestedLocalEvaluation = "$ResultsDir/$requestedLocalName-test.csv"
Validate-Checkpoint $requestedLocalBest "local" $LocalWindowSize $LocalArchitecture

if ($AgentSeed -eq 7 -and $LocalArchitecture -eq "standard") {
    $fullBest = "$ModelDir/full-cnn-seed7-best.pt"
    $fullTraining = "$ResultsDir/full-cnn-seed7-training.csv"
    $fullEvaluation = "$ResultsDir/full-cnn-seed7-test.csv"
    if (-not (Test-Path -LiteralPath $fullBest) -or
        -not (Test-Path -LiteralPath $fullTraining) -or
        -not (Test-Path -LiteralPath $fullEvaluation)) {
        throw "Existing full-cnn-seed7 baseline artifacts are required before comparison."
    }
    Validate-Checkpoint $fullBest "full" 7 "standard"
    & uv run python scripts/compare_local_baseline.py `
        --full-evaluation $fullEvaluation `
        --full-training $fullTraining `
        --full-model $fullBest `
        --local-evaluation $requestedLocalEvaluation `
        --local-training $requestedLocalTraining `
        --local-model $requestedLocalBest `
        --local-label "Local $LocalWindowSize`x$LocalWindowSize CNN" `
        --output "$ResultsDir/comparison.csv"
    Check-Exit "Baseline comparison"
}
