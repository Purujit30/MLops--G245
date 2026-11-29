$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = '.'
python -m pip install -r requirements.txt
python -m src.mp090.train
pytest -q
python -m src.mp090.monitoring
python -m src.mp090.predict
Write-Host 'Pipeline finished. Review reports/findings.yaml and predictions/holdout_predictions.csv.'
