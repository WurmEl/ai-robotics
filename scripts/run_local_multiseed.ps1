param(
    [int[]]$AgentSeeds = @(7, 17, 27),
    [switch]$Force
)

$ErrorActionPreference = "Stop"

foreach ($seed in $AgentSeeds) {
    foreach ($window in @(5, 7)) {
        Write-Host "Running local $window x $window, agent seed $seed"
        if ($Force) {
            & .\scripts\run_local_observation_baseline.ps1 `
                -LocalWindowSize $window -AgentSeed $seed -Force
        }
        else {
            & .\scripts\run_local_observation_baseline.ps1 `
                -LocalWindowSize $window -AgentSeed $seed
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Local $window seed $seed failed with exit code $LASTEXITCODE"
        }
    }
}

& uv run python scripts/summarize_local_multiseed.py `
    --results-dir results/local-baseline `
    --models-dir models/local-baseline `
    --output results/local-baseline/multiseed-summary.csv `
    --paired-output results/local-baseline/multiseed-paired.csv
if ($LASTEXITCODE -ne 0) {
    throw "Multi-seed summary failed with exit code $LASTEXITCODE"
}
