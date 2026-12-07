param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ResultsDir = "results/horizon-control"
$LayoutsPath = "data/horizon-control/10x10/layouts.pkl"
$ModelDir = "models/local-baseline"
$TaskSeed = 1001

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
& uv run python scripts/generate_horizon_control.py
if ($LASTEXITCODE -ne 0) { throw "Horizon-control benchmark validation failed." }

foreach ($seed in @(7, 17, 27)) {
    $model = "$ModelDir/local5-cnn-seed$seed-best.pt"
    if (-not (Test-Path -LiteralPath $model)) {
        throw "Required Local 5x5 checkpoint is missing: $model"
    }
    foreach ($range in @(@(5, 15), @(16, 20))) {
        $lower = $range[0]
        $upper = $range[1]
        $output = "$ResultsDir/local5-seed$seed-10x10-${lower}-${upper}-training-scale.csv"
        if (-not $Force -and (Test-Path -LiteralPath $output)) {
            Write-Host "Skipping existing result: $output"
            continue
        }
        & uv run python scripts/evaluate.py `
            --agent dqn --network cnn --observation local `
            --local-architecture standard --local-window-size 5 `
            --local-goal-normalization training-scale `
            --height 10 --width 10 --episodes 500 `
            --obstacle-probability 0.1 --agent-seed $seed `
            --task-seed $TaskSeed --layouts-path $LayoutsPath `
            --min-path-length $lower --max-path-length $upper `
            --model-path $model --max-steps 120 --output $output
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $output" }
    }
}

& uv run python scripts/summarize_horizon_control.py `
    --results-dir $ResultsDir `
    --output "$ResultsDir/horizon-control-per-seed.csv" `
    --detour-output "$ResultsDir/horizon-control-detour-bins.csv"
if ($LASTEXITCODE -ne 0) { throw "Horizon-control summary failed." }
