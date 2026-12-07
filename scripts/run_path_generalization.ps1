param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ResultsDir = "results/path-generalization"
$ModelDir = "models/local-baseline"
$LayoutsPath = "data/size-generalization/20x20/layouts.pkl"
$TaskSeed = 1001
$MaxSteps = 120

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
if (-not (Test-Path -LiteralPath $LayoutsPath)) {
    throw "Required frozen 20x20 layout dataset is missing: $LayoutsPath"
}

foreach ($seed in @(7, 17, 27)) {
    $model = "$ModelDir/local5-cnn-seed$seed-best.pt"
    if (-not (Test-Path -LiteralPath $model)) {
        throw "Required Local 5x5 checkpoint is missing: $model"
    }
    foreach ($range in @(@(5, 15), @(16, 20), @(21, 25), @(26, 30))) {
        $lower = $range[0]
        $upper = $range[1]
        $output = "$ResultsDir/local5-seed$seed-20x20-${lower}-${upper}-training-scale.csv"
        if (-not $Force -and (Test-Path -LiteralPath $output)) {
            Write-Host "Skipping existing result: $output"
            continue
        }
        & uv run python scripts/evaluate.py `
            --agent dqn --network cnn --observation local `
            --local-architecture standard --local-window-size 5 `
            --local-goal-normalization training-scale `
            --height 20 --width 20 --episodes 500 `
            --obstacle-probability 0.1 --agent-seed $seed `
            --task-seed $TaskSeed --layouts-path $LayoutsPath `
            --min-path-length $lower --max-path-length $upper `
            --model-path $model --max-steps $MaxSteps --output $output
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $output" }
    }
}

& uv run python scripts/summarize_path_generalization.py `
    --results-dir $ResultsDir `
    --output "$ResultsDir/path-generalization-per-seed.csv" `
    --clipping-output "$ResultsDir/path-generalization-clipping.csv" `
    --outcome-output "$ResultsDir/path-generalization-clipping-outcomes.csv"
if ($LASTEXITCODE -ne 0) { throw "Path-generalization summary failed." }
