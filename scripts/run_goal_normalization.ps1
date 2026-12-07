param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ResultsDir = "results/goal-normalization"
$ModelDir = "models/local-baseline"
$TaskSeed = 1001

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
& uv run python scripts/generate_size_generalization.py
if ($LASTEXITCODE -ne 0) { throw "Frozen dataset validation failed." }

foreach ($size in @(10, 15, 20)) {
    foreach ($seed in @(7, 17, 27)) {
        $model = "$ModelDir/local5-cnn-seed$seed-best.pt"
        if (-not (Test-Path -LiteralPath $model)) {
            throw "Required Local 5x5 checkpoint is missing: $model"
        }
        foreach ($mode in @("map", "training-scale")) {
            $output = "$ResultsDir/local5-seed$seed-${size}x${size}-$mode.csv"
            if (-not $Force -and (Test-Path -LiteralPath $output)) {
                Write-Host "Skipping existing result: $output"
                continue
            }
            & uv run python scripts/evaluate.py `
                --agent dqn --network cnn --observation local `
                --local-architecture standard --local-window-size 5 `
                --local-goal-normalization $mode `
                --height $size --width $size --episodes 500 `
                --obstacle-probability 0.1 --agent-seed $seed `
                --task-seed $TaskSeed `
                --layouts-path "data/size-generalization/${size}x${size}/layouts.pkl" `
                --min-path-length 5 --max-path-length 15 `
                --model-path $model --max-steps 120 --output $output
            if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $output" }
        }
    }
}

& uv run python scripts/summarize_goal_normalization.py `
    --results-dir $ResultsDir `
    --output "$ResultsDir/normalization-per-seed.csv" `
    --unclipped-output "$ResultsDir/normalization-unclipped.csv" `
    --distribution-output "$ResultsDir/normalization-distributions.csv"
if ($LASTEXITCODE -ne 0) { throw "Normalization summary failed." }
