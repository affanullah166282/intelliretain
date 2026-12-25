# IntelliRetain AI — MGT244 Final Lab Project

## Project contents
- `data/`: supplied synthetic datasets (unchanged; use relative paths).
- `starter.py`: supplied loader and simulation environment (unchanged).
- `run_pipeline.py`: feature construction, HMM filtering, PCA/K-Means, predictive models, Q-learning and policy evaluation.
- `app.py`: eight-view Streamlit application.
- `models/`: generated trained model artifacts (created after training).
- `outputs/`: generated evaluation tables and scored customers (created after training).
- `Starter.ipynb`: supplied notebook.

## Setup (Python 3.11 recommended)
Windows Command Prompt:
```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python starter.py
python run_pipeline.py
python -m streamlit run app.py
```
macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python starter.py
python run_pipeline.py
python -m streamlit run app.py
```
The first `run_pipeline.py` execution trains models and writes `models/` and `outputs/`. It is intentionally separate from dashboard scoring. Keep the supplied data folder beside the scripts.

## Important methodology
- Prediction snapshots: month 6–22. Purchase is at least one transaction in t+1. Operational churn is zero transactions in both t+1 and t+2; this is an inactivity proxy, not verified customer cancellation.
- Features are constructed from information available through month t. Customer ID and target columns are excluded from model inputs.
- HMM state order: engaged, neutral, at risk; the supplied transition/emission parameters and initial probabilities are used.
- PCA retains 90% cumulative explained variance; K-Means compares k=2…6.
- Locked test snapshots: 21–22. Development ends at 18; month 19–20 are the gap.
- Churn models: logistic regression, decision tree, random forest and RBF SVM. Threshold selection uses FP cost 2 and FN cost 9.
- Q-learning uses six actions, risk thresholds 0.30 and 0.60, six steps, three seeds and 10,000+ episodes per seed.
- Financial results are synthetic simulation outcomes. They are not evidence of real-world causal uplift.

## Reproducibility
Seeds are explicitly set in the pipeline. The starter simulator is called with NumPy `default_rng`. The run generates CSV evaluation tables and model artifacts. Do not submit `.venv`, credentials or private keys.

## Team details
Replace the contribution table with the actual names, registration numbers and verified work allocation before submission. Team ID is not provided in the uploaded brief, so name the final archive `MGT244_GroupID.zip` using your assigned group ID.
