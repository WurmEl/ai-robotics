param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ResultsDir = "results/size-generalization"
$ModelDir = "models/local-baseline"
$TaskSeed = 1001
$MaxSteps = 120

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
& uv run python scripts/generate_size_generalization.py
if ($LASTEXITCODE -ne 0) { throw "Size-generalization dataset validation failed." }

foreach ($size in @(10, 15, 20)) {
    foreach ($seed in @(7, 17, 27)) {
        $model = "$ModelDir/local5-cnn-seed$seed-best.pt"
        $output = "$ResultsDir/local5-seed$seed-${size}x${size}.csv"
        if (-not (Test-Path -LiteralPath $model)) {
            throw "Required standard Local 5x5 checkpoint is missing: $model"
        }
        if (-not $Force -and (Test-Path -LiteralPath $output)) {
            Write-Host "Skipping existing result: $output"
            continue
        }
        & uv run python scripts/evaluate.py `
            --agent dqn --network cnn --observation local `
            --local-architecture standard --local-window-size 5 `
            --height $size --width $size --episodes 500 `
            --obstacle-probability 0.1 --agent-seed $seed `
            --task-seed $TaskSeed --layouts-path "data/size-generalization/${size}x${size}/layouts.pkl" `
            --min-path-length 5 --max-path-length 15 `
            --model-path $model --max-steps $MaxSteps --output $output
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $output" }
    }
}

& uv run python scripts/summarize_size_generalization.py `
    --results-dir $ResultsDir `
    --output "$ResultsDir/size-generalization-per-seed.csv" `
    --bins-output "$ResultsDir/size-generalization-path-bins.csv"
if ($LASTEXITCODE -ne 0) { throw "Size-generalization summary failed." }
