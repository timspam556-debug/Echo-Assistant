$ErrorActionPreference = 'Stop'
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { $python = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source }
$dataRoot = if ($env:ECHO_DATA_ROOT) { $env:ECHO_DATA_ROOT } else { Join-Path $env:USERPROFILE 'Echo Ai\dataset' }
$dataset = Join-Path $dataRoot 'echo_accepted_v7'
Push-Location -LiteralPath $repo
try {
    & $python scripts/training/train_cardiacudc.py --data "$dataset" --checkpoint outputs/training/multiclass/20261116_203239_381600/best.pt --epochs 10 --threads 5 --batch-size 4 --lr 0.00001 --head-lr 0.00001 --perimeter-weight 0.02 --connectivity-weight 0.02 --device cpu @args
    $rc = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $rc
