$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $repo
$dataset = Join-Path $env:USERPROFILE 'Echo Ai\dataset\echo_accepted_v6'
python scripts/training/train_cardiacudc.py --data "$dataset" --checkpoint outputs/training/multiclass/20261116_203239_381600/best.pt --epochs 10 --threads 5 --batch-size 4 --lr 0.00001 --head-lr 0.00001 --perimeter-weight 0.02 --connectivity-weight 0.02 --device cpu
exit $LASTEXITCODE
