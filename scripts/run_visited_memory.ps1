param(
    [int[]]$AgentSeeds = @(7, 17, 27),
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ModelDir = "models/local-visited"
$ResultsDir = "results/local-visited"
$TrainLayouts = "data/train/pool50-d123.pkl"
$ValidationLayouts = "data/validation/baseline-d123.pkl"
$TestLayouts = "data/final-benchmark/test/layouts.pkl"
$HorizonLayouts = "data/horizon-control/10x10/layouts.pkl"

foreach ($path in @($TrainLayouts, $ValidationLayouts, $TestLayouts, $HorizonLayouts)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required dataset is missing: $path"
    }
}
New-Item -ItemType Directory -Force -Path $ModelDir, $ResultsDir | Out-Null

foreach ($seed in $AgentSeeds) {
    $name = "local5-visited-cnn-seed$seed"
    $model = "$ModelDir/$name.pt"
    $best = "$ModelDir/$name-best.pt"
    $trainingLog = "$ResultsDir/$name-training.csv"

    if ($Force -or -not (Test-Path -LiteralPath $best)) {
        & uv run python scripts/train_dqn.py `
            --network cnn --observation local --local-architecture standard `
            --local-memory visited --local-window-size 5 `
            --training-mode pool --height 10 --width 10 `
            --episodes 2000 --pool-size 50 --validation-size 100 `
            --obstacle-probability 0.1 --min-path-length 2 `
            --curriculum --stage-episodes 500,500,500,500 `
            --reward-shaping --shaping-alpha 0.1 --shaping-gamma 0.99 `
            --max-steps 120 --replay-capacity 50000 --learning-rate 1e-3 `
            --epsilon-decay-steps 100000 --learning-starts 2000 --learn-every 4 `
            --validation-interval 100 --checkpoint-interval 100 `
            --data-seed 123 --agent-seed $seed --task-seed 123 `
            --train-layouts-path $TrainLayouts `
            --validation-layouts-path $ValidationLayouts `
            --model-path $model --log-path $trainingLog
        if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
    }
    else {
        Write-Host "Skipping existing checkpoint: $best"
    }

    $normalOutput = "$ResultsDir/$name-test.csv"
    if ($Force -or -not (Test-Path -LiteralPath $normalOutput)) {
        & uv run python scripts/evaluate.py `
            --agent dqn --network cnn --observation local `
            --local-architecture standard --local-memory visited `
            --local-window-size 5 --local-goal-normalization training-scale `
            --height 10 --width 10 --episodes 500 --obstacle-probability 0.1 `
            --agent-seed $seed --task-seed 1001 --layouts-path $TestLayouts `
            --min-path-length 5 --max-path-length 15 `
            --model-path $best --max-steps 120 --output $normalOutput
        if ($LASTEXITCODE -ne 0) { throw "Normal evaluation failed for seed $seed" }
    }

    foreach ($range in @(@(5, 15), @(16, 20))) {
        $lower = $range[0]
        $upper = $range[1]
        $output = "$ResultsDir/$name-horizon-${lower}-${upper}.csv"
        if ($Force -or -not (Test-Path -LiteralPath $output)) {
            & uv run python scripts/evaluate.py `
                --agent dqn --network cnn --observation local `
                --local-architecture standard --local-memory visited `
                --local-window-size 5 --local-goal-normalization training-scale `
                --height 10 --width 10 --episodes 500 --obstacle-probability 0.1 `
                --agent-seed $seed --task-seed 1001 `
                --layouts-path $HorizonLayouts `
                --min-path-length $lower --max-path-length $upper `
                --model-path $best --max-steps 120 --output $output
            if ($LASTEXITCODE -ne 0) {
                throw "Horizon evaluation failed for seed $seed range $lower-$upper"
            }
        }
    }
}

& uv run python scripts/summarize_visited_memory.py `
    --visited-dir $ResultsDir `
    --baseline-dir results/local-baseline `
    --baseline-horizon-dir results/horizon-control `
    --output "$ResultsDir/visited-memory-summary.csv"
if ($LASTEXITCODE -ne 0) { throw "Visited-memory summary failed." }
