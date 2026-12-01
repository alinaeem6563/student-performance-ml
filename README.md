# Predicting Student Academic Performance

Group project: machine-learning comparison for predicting final grade (G3) from study
habits and background factors (UCI Student Performance dataset, Portuguese secondary schools).

## Setup (once)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip freeze > requirements-lock.txt
```

## Run (from the project root folder)
```bash
python -m src.eda                  # figures 1-3 + EDA tables
python -m src.run_experiments      # MAIN result: tables + figures 4-7
python -m src.sensitivity          # optional: setups A-D (slow, a few minutes)
python -m src.classification       # optional: pass/fail + confusion matrices
jupyter notebook                   # notebooks/01_eda.ipynb, 02_modelling.ipynb
```
Outputs: `reports/tables/` and `reports/figures/`. Seed: `RANDOM_STATE = 42` in `src/config.py`.

## Structure
```
data/raw/          original CSVs (never edit)
src/               config, data, preprocessing, models, evaluate, plots + runnable scripts
notebooks/         exploration and modelling notebooks
reports/           generated figures and tables
docs/              AI-use log, preprocessing justification table
```

## Ethics
Observational data: results are associations, not causes. Not a tool for labelling students.

## Authors
<names>

## Data citation
Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student
performance. In *Proceedings of FUBUTEC 2008* (pp. 5-12). EUROSIS.
