# mlops-ml-project (baseline)
## Installation
python -m venv .venv
# activer venv...
pip install -r requirements.txt

## Entrainement
python scripts/train.py

# Evaluation 
python scrips/evaluate.py

## Artefacts
- artifacts/model.joblib
- artifacts/metrics.json
- artifacts/confusion_matrix.png
- artifacts/report.json