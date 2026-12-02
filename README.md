# Predicting Machine Failure from Sensor Readings

Final project for **Introduction to Data Analytics** (BSCpE 3 DAY): *From Question to Insight*.

## Questions
1. Which sensor readings are linked to machine failure?
2. Do the product quality types (L, M, H) have different failure rates?
3. Can we predict failure from sensor readings, and does the model beat a simple baseline?

## Dataset
**AI4I 2020 Predictive Maintenance Dataset**, UCI Machine Learning Repository.
10,000 rows, one row per machine run. License: CC BY 4.0. The data is **synthetic** (generated to look like real industrial data).

Citation: *AI4I 2020 Predictive Maintenance Dataset* [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
Introductory paper: S. Matzka (2020), "Explainable Artificial Intelligence for Predictive Maintenance Applications."

## Project layout
```
data/raw/        original CSV (ai4i2020.csv)
data/processed/  cleaned CSV (created by the analysis)
notebooks/       analysis.ipynb  (the main walkthrough)
src/             analysis.py (same steps as the notebook, run from the terminal), download_data.py
figures/         charts saved by the analysis
results/         metrics.json: every number we report
tests/           make_standin_data.py (FAKE data, only to test that the code runs)
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run everything, raw data to results
```bash
python src/download_data.py      # or place the CSV at data/raw/ai4i2020.csv yourself
python src/analysis.py           # cleans, tests, models; writes data/processed, figures/, results/
jupyter notebook notebooks/analysis.ipynb   # same steps with the explanations
```
A random seed (`SEED = 42`) is set wherever randomness is used, so reruns give the same results.

## What the analysis does
- **Clean:** checks size, types, missing values, duplicates, ranges; every change is logged with a reason.
- **Explore:** summary numbers and 6 charts; outliers found with the 1.5 x IQR rule.
- **Test:** chi-square test of failure vs product type, with assumption check and effect size (Cramer's V).
- **Model:** logistic regression and decision tree (scikit-learn), stratified train/test split, compared to an "always no failure" baseline, with precision and recall.
- **Leakage and overfitting:** failure-mode flags (TWF, HDF, PWF, OSF, RNF) and IDs are excluded from the inputs; model choice uses cross-validation on the training set only; train vs test scores are compared.

## Limits
Synthetic data; failures are rare (class imbalance); correlation is not causation; one train/test split.

## Team
Alre L. Rama, [Member 2], [Member 3], [Member 4]
