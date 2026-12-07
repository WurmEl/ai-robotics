$ErrorActionPreference = "Stop"

# ============================================================
# FINAL MILESTONE BENCHMARK
#
# All evaluation uses the SAME:
#   - 500 frozen layouts
#   - start/goal task seed
#   - 10x10 maps
#   - max 120 steps
#
# Outputs:
#   results/milestone-final/summary.csv
#   results/milestone-final/aggregate.csv
#   plus one raw CSV per evaluated model
# ============================================================


# ============================================================
# CONFIG
# ============================================================

$TestEpisodes = 500
$TestTaskSeed = 1001

$TestDataDir = "data/final-benchmark"
$TestLayouts = "$TestDataDir/test/layouts.pkl"

$ResultsDir = "results/milestone-final"
$ImitationModelDir = "models/milestone-final-imitation"

$LargeImitationTrainData = "data/train/baseline-d123-imitation-100tasks.npz"
$ImitationValidationData = "data/validation/baseline-d123-imitation.npz"

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
New-Item -ItemType Directory -Force -Path $ImitationModelDir | Out-Null


# ============================================================
# HELPER: CHECK COMMAND
# ============================================================

function Check-Exit {
    param([string]$Name)

    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}


# ============================================================
# 1. MAKE SURE FINAL FROZEN TEST SET EXISTS
#
# generate_datasets.py uses:
# test seed = supplied seed + 2
#
# 997 -> final test seed 999
# ============================================================

if (-not (Test-Path $TestLayouts)) {

    Write-Host ""
    Write-Host "Creating frozen final test set..."

    & uv run python scripts/generate_datasets.py `
        --height 10 `
        --width 10 `
        --obstacle-probability 0.1 `
        --min-path-length 2 `
        --train 1 `
        --validation 1 `
        --test $TestEpisodes `
        --seed 997 `
        --output-dir $TestDataDir |
        Out-Null

    Check-Exit "Final test-set generation"

    Write-Host "Created: $TestLayouts"
}
else {
    Write-Host ""
    Write-Host "Using frozen final test set:"
    Write-Host "  $TestLayouts"
}


# ============================================================
# 2. MAKE SURE LARGE IMITATION TRAINING DATA EXISTS
# ============================================================

if (-not (Test-Path $LargeImitationTrainData)) {

    Write-Host ""
    Write-Host "Generating large imitation training dataset..."

    & uv run python scripts/generate_imitation_dataset.py `
        --height 10 `
        --width 10 `
        --layouts-path data/train/baseline-d123.pkl `
        --task-seed 31 `
        --tasks-per-layout 100 `
        --min-path-length 2 `
        --output $LargeImitationTrainData

    Check-Exit "Large imitation dataset generation"
}


if (-not (Test-Path $ImitationValidationData)) {

    Write-Host ""
    Write-Host "Generating imitation validation dataset..."

    & uv run python scripts/generate_imitation_dataset.py `
        --height 10 `
        --width 10 `
        --layouts-path data/validation/baseline-d123.pkl `
        --task-seed 22 `
        --tasks-per-layout 5 `
        --min-path-length 2 `
        --output $ImitationValidationData

    Check-Exit "Imitation validation dataset generation"
}


# ============================================================
# 3. TRAIN LARGE IMITATION MODELS
#
# We want seeds 7, 17, 27 for a proper multi-seed result.
#
# Skip training if best checkpoint already exists.
# ============================================================

$ImitationSeeds = @(7, 17, 27)

foreach ($Seed in $ImitationSeeds) {

    $ModelPath = "$ImitationModelDir/imitation-large-seed$Seed.pt"
    $BestModelPath = "$ImitationModelDir/imitation-large-seed$Seed-best.pt"
    $LogPath = "$ResultsDir/imitation-large-seed$Seed-training.csv"

    if (Test-Path $BestModelPath) {

        Write-Host ""
        Write-Host "Using existing imitation seed $Seed checkpoint."

        continue
    }

    # Reuse the already trained seed-7 checkpoint if available.
    if (
        $Seed -eq 7 -and
        (Test-Path "models/imitation-next/imitation-100tasks-seed7-best.pt")
    ) {

        Write-Host ""
        Write-Host "Copying existing large imitation seed 7 checkpoint..."

        Copy-Item `
            "models/imitation-next/imitation-100tasks-seed7-best.pt" `
            $BestModelPath

        continue
    }

    Write-Host ""
    Write-Host "=============================================="
    Write-Host "Training imitation seed $Seed"
    Write-Host "=============================================="

    & uv run python scripts/train_imitation.py `
        --train-data $LargeImitationTrainData `
        --validation-data $ImitationValidationData `
        --height 10 `
        --width 10 `
        --epochs 30 `
        --batch-size 128 `
        --learning-rate 1e-3 `
        --seed $Seed `
        --model-path $ModelPath `
        --log-path $LogPath

    Check-Exit "Imitation seed $Seed training"
}


# ============================================================
# 4. EVALUATE A*
# ============================================================

Write-Host ""
Write-Host "Evaluating A*..."

& uv run python scripts/evaluate.py `
    --agent astar `
    --height 10 `
    --width 10 `
    --episodes $TestEpisodes `
    --obstacle-probability 0.1 `
    --task-seed $TestTaskSeed `
    --layouts-path $TestLayouts `
    --max-steps 120 `
    --output "$ResultsDir/astar.csv" |
    Out-Null

Check-Exit "A* evaluation"

Write-Host "A* done."


# ============================================================
# 5. VANILLA DQN - MAIN MULTI-SEED BASELINE
# ============================================================

$VanillaModels = @(

    @{
        Name = "dqn-pool50-seed7"
        Path = "models/long2000-agent7-best.pt"
    },

    @{
        Name = "dqn-pool50-seed17"
        Path = "models/long2000-agent17-best.pt"
    },

    @{
        Name = "dqn-pool50-seed27"
        Path = "models/long2000-agent27-best.pt"
    }
)

foreach ($Item in $VanillaModels) {

    if (-not (Test-Path $Item.Path)) {
        Write-Warning "Missing: $($Item.Path)"
        continue
    }

    Write-Host ""
    Write-Host "Evaluating $($Item.Name)..."

    & uv run python scripts/evaluate.py `
        --agent dqn `
        --network cnn `
        --height 10 `
        --width 10 `
        --episodes $TestEpisodes `
        --obstacle-probability 0.1 `
        --task-seed $TestTaskSeed `
        --layouts-path $TestLayouts `
        --model-path $Item.Path `
        --max-steps 120 `
        --output "$ResultsDir/$($Item.Name).csv" |
        Out-Null

    Check-Exit $Item.Name
}


# ============================================================
# 6. POOL100 DQN
#
# Retain because we already ran the training-layout-diversity
# experiment across three seeds.
# ============================================================

$Pool100Models = @(

    @{
        Name = "dqn-pool100-seed7"
        Path = "models/pool100-agent7-best.pt"
    },

    @{
        Name = "dqn-pool100-seed17"
        Path = "models/pool100-agent17-best.pt"
    },

    @{
        Name = "dqn-pool100-seed27"
        Path = "models/pool100-agent27-best.pt"
    }
)

foreach ($Item in $Pool100Models) {

    if (-not (Test-Path $Item.Path)) {
        Write-Warning "Missing: $($Item.Path)"
        continue
    }

    Write-Host ""
    Write-Host "Evaluating $($Item.Name)..."

    & uv run python scripts/evaluate.py `
        --agent dqn `
        --network cnn `
        --height 10 `
        --width 10 `
        --episodes $TestEpisodes `
        --obstacle-probability 0.1 `
        --task-seed $TestTaskSeed `
        --layouts-path $TestLayouts `
        --model-path $Item.Path `
        --max-steps 120 `
        --output "$ResultsDir/$($Item.Name).csv" |
        Out-Null

    Check-Exit $Item.Name
}


# ============================================================
# 7. ADVANCED DQN VARIANTS - SEED 7
# ============================================================

$AdvancedModels = @(

    @{
        Name = "double-dqn-seed7"
        Path = "models/advanced-dqn/double-dqn-agent7-best.pt"
        Double = $true
        Dueling = $false
    },

    @{
        Name = "dueling-dqn-seed7"
        Path = "models/advanced-dqn/dueling-dqn-agent7-best.pt"
        Double = $false
        Dueling = $true
    },

    @{
        Name = "double-dueling-dqn-seed7"
        Path = "models/advanced-dqn/double-dueling-agent7-best.pt"
        Double = $true
        Dueling = $true
    }
)

foreach ($Item in $AdvancedModels) {

    if (-not (Test-Path $Item.Path)) {
        Write-Warning "Missing: $($Item.Path)"
        continue
    }

    Write-Host ""
    Write-Host "Evaluating $($Item.Name)..."

    $Args = @(

        "run",
        "python",
        "scripts/evaluate.py",

        "--agent", "dqn",
        "--network", "cnn",

        "--height", "10",
        "--width", "10",

        "--episodes", "$TestEpisodes",
        "--obstacle-probability", "0.1",

        "--task-seed", "$TestTaskSeed",
        "--layouts-path", $TestLayouts,

        "--model-path", $Item.Path,

        "--max-steps", "120",

        "--output", "$ResultsDir/$($Item.Name).csv"
    )

    if ($Item.Double) {
        $Args += "--double-dqn"
    }

    if ($Item.Dueling) {
        $Args += "--dueling"
    }

    & uv @Args | Out-Null

    Check-Exit $Item.Name
}


# ============================================================
# 8. DQN ABLATIONS - SEED 7
#
# Include if checkpoints still exist.
# ============================================================

$Ablations = @(

    @{
        Name = "dqn-no-shaping-seed7"
        Path = "models/ablation-no-shaping-agent7-best.pt"
    },

    @{
        Name = "dqn-no-curriculum-seed7"
        Path = "models/ablation-no-curriculum-agent7-best.pt"
    },

    @{
        Name = "dqn-plain-seed7"
        Path = "models/ablation-plain-cnn-agent7-best.pt"
    }
)

foreach ($Item in $Ablations) {

    if (-not (Test-Path $Item.Path)) {
        Write-Warning "Skipping missing ablation: $($Item.Path)"
        continue
    }

    Write-Host ""
    Write-Host "Evaluating $($Item.Name)..."

    & uv run python scripts/evaluate.py `
        --agent dqn `
        --network cnn `
        --height 10 `
        --width 10 `
        --episodes $TestEpisodes `
        --obstacle-probability 0.1 `
        --task-seed $TestTaskSeed `
        --layouts-path $TestLayouts `
        --model-path $Item.Path `
        --max-steps 120 `
        --output "$ResultsDir/$($Item.Name).csv" |
        Out-Null

    Check-Exit $Item.Name
}


# ============================================================
# 9. SMALL-DATA IMITATION - SEED 7
#
# 20 expert tasks/layout.
# ============================================================

$SmallImitation = "models/imitation-cnn-seed7-best.pt"

if (Test-Path $SmallImitation) {

    Write-Host ""
    Write-Host "Evaluating small-data imitation..."

    & uv run python scripts/evaluate.py `
        --agent imitation `
        --network cnn `
        --height 10 `
        --width 10 `
        --episodes $TestEpisodes `
        --obstacle-probability 0.1 `
        --task-seed $TestTaskSeed `
        --layouts-path $TestLayouts `
        --model-path $SmallImitation `
        --max-steps 120 `
        --output "$ResultsDir/imitation-small-seed7.csv" |
        Out-Null

    Check-Exit "Small imitation"
}


# ============================================================
# 10. LARGE-DATA IMITATION - THREE SEEDS
# ============================================================

foreach ($Seed in $ImitationSeeds) {

    $BestModelPath = "$ImitationModelDir/imitation-large-seed$Seed-best.pt"

    if (-not (Test-Path $BestModelPath)) {
        Write-Warning "Missing imitation checkpoint: $BestModelPath"
        continue
    }

    Write-Host ""
    Write-Host "Evaluating large imitation seed $Seed..."

    & uv run python scripts/evaluate.py `
        --agent imitation `
        --network cnn `
        --height 10 `
        --width 10 `
        --episodes $TestEpisodes `
        --obstacle-probability 0.1 `
        --task-seed $TestTaskSeed `
        --layouts-path $TestLayouts `
        --model-path $BestModelPath `
        --max-steps 120 `
        --output "$ResultsDir/imitation-large-seed$Seed.csv" |
        Out-Null

    Check-Exit "Imitation seed $Seed"
}


# ============================================================
# 11. BUILD PER-MODEL SUMMARY
#
# Metrics:
#   success rate
#   timeout rate
#   mean steps overall
#   mean steps on successful episodes
#   path ratio on successful episodes
#   collisions
#   collisions on failed episodes
#   decision time
# ============================================================

Write-Host ""
Write-Host "Building summary CSV..."

$Summary = @()

$EvaluationFiles = Get-ChildItem "$ResultsDir/*.csv" |
    Where-Object {
        $_.Name -ne "summary.csv" -and
        $_.Name -ne "aggregate.csv" -and
        $_.Name -notlike "*training.csv"
    }

foreach ($File in $EvaluationFiles) {

    $Rows = @(Import-Csv $File.FullName)

    if ($Rows.Count -eq 0) {
        continue
    }

    # Ignore anything that is not an evaluation CSV.
    if (-not ($Rows[0].PSObject.Properties.Name -contains "success")) {
        continue
    }

    $Successes = @(
        $Rows | Where-Object { $_.success -eq "True" }
    )

    $Failures = @(
        $Rows | Where-Object { $_.success -ne "True" }
    )

    $SuccessRate = $Successes.Count / $Rows.Count
    $TimeoutRate = $Failures.Count / $Rows.Count


    $MeanSteps = (
        $Rows |
        ForEach-Object { [double]$_.steps } |
        Measure-Object -Average
    ).Average


    if ($Successes.Count -gt 0) {

        $MeanSuccessSteps = (
            $Successes |
            ForEach-Object { [double]$_.steps } |
            Measure-Object -Average
        ).Average

        $MeanPathRatio = (
            $Successes |
            ForEach-Object {
                [double]$_.path_length /
                [double]$_.optimal_path_length
            } |
            Measure-Object -Average
        ).Average
    }
    else {
        $MeanSuccessSteps = [double]::NaN
        $MeanPathRatio = [double]::NaN
    }


    $MeanCollisions = (
        $Rows |
        ForEach-Object { [double]$_.collisions } |
        Measure-Object -Average
    ).Average


    if ($Failures.Count -gt 0) {

        $MeanFailureCollisions = (
            $Failures |
            ForEach-Object { [double]$_.collisions } |
            Measure-Object -Average
        ).Average
    }
    else {
        $MeanFailureCollisions = 0
    }


    $MeanDecisionMs = (
        $Rows |
        ForEach-Object {
            1000.0 * [double]$_.mean_decision_time
        } |
        Measure-Object -Average
    ).Average

    if ($Rows[0].PSObject.Properties.Name -contains "revisit_count") {
        $MeanRevisits = (
            $Rows |
            ForEach-Object { [double]$_.revisit_count } |
            Measure-Object -Average
        ).Average
    }
    else {
        $MeanRevisits = [double]::NaN
    }

    if ($Rows[0].PSObject.Properties.Name -contains "unique_position_ratio") {
        $MeanUniquePositionRatio = (
            $Rows |
            ForEach-Object { [double]$_.unique_position_ratio } |
            Measure-Object -Average
        ).Average
    }
    else {
        $MeanUniquePositionRatio = [double]::NaN
    }


    $MeanEpisodeRuntimeMs = (
        $Rows |
        ForEach-Object {
            1000.0 * [double]$_.episode_runtime
        } |
        Measure-Object -Average
    ).Average


    $Summary += [PSCustomObject]@{

        Configuration = $File.BaseName

        Episodes = $Rows.Count

        SuccessRate = [math]::Round(
            $SuccessRate,
            4
        )

        TimeoutRate = [math]::Round(
            $TimeoutRate,
            4
        )

        MeanSteps = [math]::Round(
            $MeanSteps,
            3
        )

        MeanSuccessSteps = [math]::Round(
            $MeanSuccessSteps,
            3
        )

        MeanPathRatio = [math]::Round(
            $MeanPathRatio,
            4
        )

        MeanCollisions = [math]::Round(
            $MeanCollisions,
            3
        )

        MeanFailureCollisions = [math]::Round(
            $MeanFailureCollisions,
            3
        )

        MeanDecisionMs = [math]::Round(
            $MeanDecisionMs,
            6
        )

        MeanRevisits = [math]::Round(
            $MeanRevisits,
            3
        )

        MeanUniquePositionRatio = [math]::Round(
            $MeanUniquePositionRatio,
            4
        )

        MeanEpisodeRuntimeMs = [math]::Round(
            $MeanEpisodeRuntimeMs,
            6
        )
    }
}


$Summary |
    Sort-Object Configuration |
    Export-Csv `
        -NoTypeInformation `
        -Path "$ResultsDir/summary.csv"


# ============================================================
# 12. MULTI-SEED AGGREGATE
#
# Groups:
#   vanilla DQN pool50
#   vanilla DQN pool100
#   large imitation
# ============================================================

function Get-Mean {
    param([double[]]$Values)

    return (
        $Values |
        Measure-Object -Average
    ).Average
}


function Get-SampleStd {
    param([double[]]$Values)

    if ($Values.Count -lt 2) {
        return 0.0
    }

    $Mean = Get-Mean $Values

    $Squared = @(
        $Values |
        ForEach-Object {
            [math]::Pow($_ - $Mean, 2)
        }
    )

    return [math]::Sqrt(
        ($Squared | Measure-Object -Sum).Sum /
        ($Values.Count - 1)
    )
}


$Groups = @(

    @{
        Name = "dqn-pool50"
        Pattern = "dqn-pool50-seed*"
    },

    @{
        Name = "dqn-pool100"
        Pattern = "dqn-pool100-seed*"
    },

    @{
        Name = "imitation-large"
        Pattern = "imitation-large-seed*"
    }
)


$Aggregate = @()

foreach ($Group in $Groups) {

    $Rows = @(
        $Summary |
        Where-Object {
            $_.Configuration -like $Group.Pattern
        }
    )

    if ($Rows.Count -eq 0) {
        continue
    }


    $Success = @(
        $Rows |
        ForEach-Object {
            [double]$_.SuccessRate
        }
    )


    $SuccessSteps = @(
        $Rows |
        ForEach-Object {
            [double]$_.MeanSuccessSteps
        }
    )


    $PathRatio = @(
        $Rows |
        ForEach-Object {
            [double]$_.MeanPathRatio
        }
    )


    $Decision = @(
        $Rows |
        ForEach-Object {
            [double]$_.MeanDecisionMs
        }
    )


    $Aggregate += [PSCustomObject]@{

        Approach = $Group.Name

        Seeds = $Rows.Count

        MeanSuccessRate = [math]::Round(
            (Get-Mean $Success),
            4
        )

        StdSuccessRate = [math]::Round(
            (Get-SampleStd $Success),
            4
        )

        MeanSuccessSteps = [math]::Round(
            (Get-Mean $SuccessSteps),
            3
        )

        MeanPathRatio = [math]::Round(
            (Get-Mean $PathRatio),
            4
        )

        MeanDecisionMs = [math]::Round(
            (Get-Mean $Decision),
            6
        )
    }
}


$Aggregate |
    Export-Csv `
        -NoTypeInformation `
        -Path "$ResultsDir/aggregate.csv"


# ============================================================
# 13. TERMINAL SUMMARY
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host "FINAL MILESTONE TEST COMPLETE"
Write-Host "============================================================"

Write-Host ""
Write-Host "PER-MODEL RESULTS"
Write-Host ""

$Summary |
    Sort-Object SuccessRate -Descending |
    Format-Table `
        Configuration,
        SuccessRate,
        TimeoutRate,
        MeanSuccessSteps,
        MeanPathRatio,
        MeanCollisions,
        MeanFailureCollisions,
        MeanDecisionMs `
        -AutoSize


Write-Host ""
Write-Host "MULTI-SEED RESULTS"
Write-Host ""

$Aggregate |
    Format-Table -AutoSize


Write-Host ""
Write-Host "Saved:"
Write-Host "  $ResultsDir/summary.csv"
Write-Host "  $ResultsDir/aggregate.csv"
Write-Host ""