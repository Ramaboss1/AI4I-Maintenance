"""Full analysis pipeline: raw CSV -> cleaned CSV, charts, test, model, results/metrics.json.

Run from the repo root:  python src/analysis.py
(Generated from the same cells as notebooks/analysis.ipynb.)
"""
import matplotlib
matplotlib.use("Agg")  # no pop-up windows when run as a script

# # Predicting Machine Failure from Sensor Readings
#
# **Course:** Introduction to Data Analytics (BSCpE 3 DAY) · **Dataset:** AI4I 2020 Predictive Maintenance (UCI)
#
# **Our questions**
# 1. Which sensor readings are linked to machine failure?
# 2. Do the product quality types (L, M, H) have different failure rates?
# 3. Can we predict failure from sensor readings, and does the model beat a simple baseline?
#
# Run this notebook top to bottom. Every random step uses `SEED`, so results are repeatable.

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = ROOT / "data" / "raw" / "ai4i2020.csv"
CLEAN_FILE = ROOT / "data" / "processed" / "ai4i2020_clean.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
for d in (CLEAN_FILE.parent, FIG_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

results = {}  # everything we report is stored here and saved to results/metrics.json


def finish(name):
    """Save the current figure to figures/ and show it."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    pass
    plt.close()

# ## Step 1. Look at the data
# Check size, column types, missing values, and duplicates before changing anything.

if not RAW_FILE.exists():
    raise FileNotFoundError(
        f"{RAW_FILE} not found. Run `python src/download_data.py` or download the CSV "
        "from the UCI page (see README) and place it there."
    )

df_raw = pd.read_csv(RAW_FILE)
print("Shape (rows, columns):", df_raw.shape)
print()
print(df_raw.dtypes)
print()
print("Missing values per column:")
print(df_raw.isna().sum())
print()
print("Fully duplicated rows:", int(df_raw.duplicated().sum()))
df_raw.head()

# ## Step 2. Fix problems (every change is logged with a reason)

cleaning_log = []  # (what we did, why)
df = df_raw.copy()

# 2a. Tidy column names: lower case, no units or brackets (easier to code with).
rename = {
    "UDI": "row_id", "UID": "row_id", "Product ID": "product_id", "Type": "type",
    "Air temperature [K]": "air_temp_k", "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm", "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min", "Machine failure": "machine_failure",
    "TWF": "twf", "HDF": "hdf", "PWF": "pwf", "OSF": "osf", "RNF": "rnf",
}
df = df.rename(columns=rename)
cleaning_log.append(("Renamed columns to short snake_case names",
                     "Units in names ([K], [rpm]) make code harder to write; units are kept in this log."))

# 2b. Duplicates
n_dup = int(df.duplicated().sum())
df = df.drop_duplicates()
cleaning_log.append((f"Removed {n_dup} fully duplicated rows",
                     "Repeated entries would count the same machine run twice."))

# 2c. Missing values
n_missing_rows = int(df.isna().any(axis=1).sum())
df = df.dropna()
cleaning_log.append((f"Dropped {n_missing_rows} rows with missing values",
                     "Only needed if any exist; the UCI page says there are none."))

# 2d. Validate categories and ranges (we check, we do not assume)
bad_type = int((~df["type"].isin(["L", "M", "H"])).sum())
bad_target = int((~df["machine_failure"].isin([0, 1])).sum())
bad_range = int(((df["air_temp_k"] < 250) | (df["air_temp_k"] > 400) |
                 (df["process_temp_k"] < 250) | (df["process_temp_k"] > 400) |
                 (df["rot_speed_rpm"] <= 0) | (df["torque_nm"] <= 0) |
                 (df["tool_wear_min"] < 0)).sum())
df = df[df["type"].isin(["L", "M", "H"]) & df["machine_failure"].isin([0, 1])]
cleaning_log.append((f"Checked categories and physical ranges: {bad_type} bad type values, "
                     f"{bad_target} non-binary targets, {bad_range} impossible sensor values",
                     "Temperatures in kelvin, speed and torque must be positive, wear cannot be negative."))

# 2e. Consistency between the overall failure flag and the failure-mode flags
mode_cols = ["twf", "hdf", "pwf", "osf", "rnf"]
any_mode = df[mode_cols].sum(axis=1) > 0
flag_no_fail = int((any_mode & (df["machine_failure"] == 0)).sum())
fail_no_flag = int((~any_mode & (df["machine_failure"] == 1)).sum())
cleaning_log.append((f"Found {flag_no_fail} rows with a failure-mode flag but machine_failure = 0, "
                     f"and {fail_no_flag} rows with machine_failure = 1 but no mode flag. Kept them.",
                     "These are small inconsistencies in the source data; we report them rather than guess a fix. "
                     "We use machine_failure as the target as published."))

# 2f. New feature: temperature gap (process minus air). Heat that cannot escape is a known failure cause.
df["temp_diff_k"] = df["process_temp_k"] - df["air_temp_k"]
cleaning_log.append(("Added temp_diff_k = process_temp_k - air_temp_k",
                     "The gap between the two temperatures may matter more than either alone."))

df = df.reset_index(drop=True)
print(f"Rows: {len(df_raw)} before -> {len(df)} after cleaning")
for i, (what, why) in enumerate(cleaning_log, 1):
    print(f"{i}. {what}\n   Why: {why}")

results["rows_raw"] = int(len(df_raw))
results["rows_clean"] = int(len(df))
results["cleaning_log"] = cleaning_log

# ### Outliers
# We flag values outside 1.5 x IQR (the same rule a box plot uses). Then we ask: are these outliers errors, or real extreme runs that matter for failure?

num_cols = ["air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min", "temp_diff_k"]

rows = []
for c in num_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    is_out = (df[c] < low) | (df[c] > high)
    rows.append({
        "column": c,
        "outliers": int(is_out.sum()),
        "pct_outliers": round(100 * is_out.mean(), 2),
        "failure_rate_outliers_%": round(100 * df.loc[is_out, "machine_failure"].mean(), 2) if is_out.any() else np.nan,
        "failure_rate_rest_%": round(100 * df.loc[~is_out, "machine_failure"].mean(), 2),
    })
outlier_table = pd.DataFrame(rows)
print(outlier_table.to_string(index=False))
results["outlier_table"] = outlier_table.to_dict(orient="records")

# **Decision (edit this after you read the table above):** keep the outliers. They are not typing errors (all values pass the range checks).
# If outlier rows fail more often than the rest, removing them would delete the very runs we want to understand.

df.to_csv(CLEAN_FILE, index=False)
print("Saved cleaned data to", CLEAN_FILE.relative_to(ROOT))

# ## Step 3. Explore: summary numbers

summary = df[num_cols].agg(["count", "mean", "median", "std", "min", "max"]).T.round(2)
print(summary)
results["summary_numbers"] = summary.reset_index().rename(columns={"index": "column"}).to_dict(orient="records")

n_fail = int(df["machine_failure"].sum())
fail_rate = df["machine_failure"].mean()
print(f"\nFailures: {n_fail} of {len(df)} runs ({100 * fail_rate:.2f}%)")
results["n_failures"] = n_fail
results["failure_rate"] = float(fail_rate)

print("\nMean by outcome:")
by_outcome = df.groupby("machine_failure")[num_cols].mean().round(2)
print(by_outcome)
results["mean_by_outcome"] = by_outcome.reset_index().to_dict(orient="records")

print("\nRuns per product type:")
print(df["type"].value_counts())

# ## Step 4. Explore: charts

# Chart 1: how many runs failed? (class balance)
counts = df["machine_failure"].map({0: "No failure", 1: "Failure"}).value_counts()
ax = counts.plot(kind="bar", color=["#4c72b0", "#c44e52"], rot=0)
ax.set_title("Most runs do not fail (the classes are very unbalanced)")
ax.set_ylabel("Number of machine runs")
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
finish("01_class_balance.png")

# Chart 2: shape of each sensor reading
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, c in zip(axes.ravel(), num_cols):
    sns.histplot(df[c], bins=40, ax=ax, color="#4c72b0")
    ax.set_title(c)
fig.suptitle("Distribution of each sensor reading", y=1.02)
finish("02_distributions.png")

# Chart 3: do failed runs look different? (box plots by outcome)
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, c in zip(axes.ravel(), num_cols):
    sns.boxplot(data=df, x="machine_failure", y=c, hue="machine_failure",
                palette=["#4c72b0", "#c44e52"], legend=False, ax=ax)
    ax.set_xticks([0, 1], ["No failure", "Failure"])
    ax.set_xlabel("")
    ax.set_title(c)
fig.suptitle("Sensor readings for runs that failed vs did not fail", y=1.02)
finish("03_boxplots_by_failure.png")

# Chart 4: which readings move together? (correlation)
corr = df[num_cols + ["machine_failure"]].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Correlation between readings and failure")
finish("04_correlation_heatmap.png")
results["corr_with_failure"] = corr["machine_failure"].drop("machine_failure").round(3).to_dict()

# Chart 5: failure rate by product type, with 95% confidence intervals
def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion."""
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half

type_rows = []
for t in ["L", "M", "H"]:
    sub = df[df["type"] == t]
    k, n = int(sub["machine_failure"].sum()), len(sub)
    lo, hi = wilson(k, n)
    type_rows.append({"type": t, "runs": n, "failures": k, "rate": k / n, "ci_low": lo, "ci_high": hi})
type_table = pd.DataFrame(type_rows)
print(type_table.round(4).to_string(index=False))
results["failure_by_type"] = type_table.to_dict(orient="records")

plt.figure(figsize=(6, 4.5))
err = [type_table["rate"] - type_table["ci_low"], type_table["ci_high"] - type_table["rate"]]
plt.bar(type_table["type"], 100 * type_table["rate"], yerr=[100 * e for e in err], capsize=6, color="#4c72b0")
plt.title("Failure rate by product quality type (95% CI)")
plt.xlabel("Product type (L = low, M = medium, H = high quality)")
plt.ylabel("Failure rate (%)")
finish("05_failure_rate_by_type.png")

# Chart 6: the relationship between two variables (torque vs rotational speed)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df[df.machine_failure == 0], x="rot_speed_rpm", y="torque_nm",
                color="#4c72b0", alpha=0.25, s=12, label="No failure")
sns.scatterplot(data=df[df.machine_failure == 1], x="rot_speed_rpm", y="torque_nm",
                color="#c44e52", alpha=0.9, s=22, label="Failure")
plt.title("Torque vs rotational speed: where do failures happen?")
plt.xlabel("Rotational speed (rpm)")
plt.ylabel("Torque (Nm)")
finish("06_torque_vs_speed.png")

# ## Step 5. Statistical test: do failure rates differ by product type? (Question 2)
#
# **Test:** chi-square test of independence between `type` and `machine_failure`.
# - H0: failure and product type are independent (same failure rate for L, M, H).
# - H1: failure rate differs by type.
#
# **Assumptions to check:** (1) both variables are categorical, (2) each row is a separate run (independent observations), (3) every expected count is at least 5.

table = pd.crosstab(df["type"], df["machine_failure"])
chi2, p_value, dof, expected = stats.chi2_contingency(table)
min_expected = float(expected.min())
cramers_v = math.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))

print("Observed counts:")
print(table)
print("\nExpected counts if type did not matter:")
print(pd.DataFrame(expected, index=table.index, columns=table.columns).round(1))
print(f"\nSmallest expected count: {min_expected:.1f} (need >= 5) -> assumption met: {min_expected >= 5}")
print(f"Chi-square = {chi2:.3f}, degrees of freedom = {dof}, p-value = {p_value:.4g}")
print(f"Effect size (Cramer's V) = {cramers_v:.3f}  (0 = no link, 1 = perfect link)")
print("Result at 5% level:", "statistically significant" if p_value < 0.05 else "NOT statistically significant")

results["chi_square"] = {"chi2": float(chi2), "dof": int(dof), "p_value": float(p_value),
                         "min_expected_count": min_expected, "cramers_v": float(cramers_v),
                         "significant_at_5pct": bool(p_value < 0.05)}

# **How to read it:** a small p-value says the differences are unlikely to be luck alone. Cramer's V says how big the difference is.
# A result can be statistically significant and still small in practice, so say both in your talk.

# ## Step 6. Prediction model (Question 3)
#
# **Target:** `machine_failure` (1 = failed). **Inputs:** product type and the sensor readings.
#
# **How we avoid data leakage**
# - The five failure-mode flags (`twf`, `hdf`, `pwf`, `osf`, `rnf`) are dropped. They describe the failure itself, so a real maintenance team would not have them *before* the breakdown.
# - ID columns are dropped (they carry no physical meaning).
# - The data is split into train and test **before** any fitting. Scaling is done inside a pipeline, so it learns only from the training data.
#
# **How we check for overfitting:** compare scores on the training set with the test set, and choose between models using cross-validation on the training set only. The test set is used once, at the end.
#
# **Baseline:** always predict "no failure". Because failures are rare, this looks accurate, so we also report precision and recall.

feature_cols = ["type", "air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min", "temp_diff_k"]
X = df[feature_cols]
y = df["machine_failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)  # stratify keeps the failure share equal in both parts
print(f"Train: {len(X_train)} rows ({y_train.mean():.2%} failures)")
print(f"Test:  {len(X_test)} rows ({y_test.mean():.2%} failures)")

num_features = [c for c in feature_cols if c != "type"]
def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("type", OneHotEncoder(drop="first", categories=[["L", "M", "H"]]), ["type"]),
    ])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

logreg = Pipeline([("prep", make_preprocessor()),
                   ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))])

tree_search = GridSearchCV(
    Pipeline([("prep", make_preprocessor()),
              ("model", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))]),
    param_grid={"model__max_depth": [2, 3, 4, 5, 6, 8, 10]},
    scoring="f1", cv=cv)
tree_search.fit(X_train, y_train)
tree = tree_search.best_estimator_
print("Best decision-tree depth (chosen by cross-validation on train only):", tree_search.best_params_["model__max_depth"])

logreg_cv_f1 = cross_val_score(logreg, X_train, y_train, scoring="f1", cv=cv).mean()
tree_cv_f1 = tree_search.best_score_
print(f"Cross-validated F1 on train  ->  logistic regression: {logreg_cv_f1:.3f}   decision tree: {tree_cv_f1:.3f}")

logreg.fit(X_train, y_train)
models = {"Baseline (always 'no failure')": baseline, "Logistic regression": logreg, "Decision tree": tree}
final_name = "Logistic regression" if logreg_cv_f1 >= tree_cv_f1 else "Decision tree"
print("Model chosen by cross-validation:", final_name)

def scores(model, X_, y_):
    pred = model.predict(X_)
    return {
        "accuracy": accuracy_score(y_, pred),
        "precision": precision_score(y_, pred, zero_division=0),
        "recall": recall_score(y_, pred, zero_division=0),
        "f1": f1_score(y_, pred, zero_division=0),
    }

rows = []
for name, m in models.items():
    te, tr = scores(m, X_test, y_test), scores(m, X_train, y_train)
    rows.append({"model": name, **{f"test_{k}": v for k, v in te.items()}, "train_f1": tr["f1"]})
comparison = pd.DataFrame(rows)
print(comparison.round(3).to_string(index=False))

results["model_comparison"] = comparison.to_dict(orient="records")
results["chosen_model"] = final_name
results["cv_f1_train"] = {"Logistic regression": float(logreg_cv_f1), "Decision tree": float(tree_cv_f1)}
results["tree_best_depth"] = int(tree_search.best_params_["model__max_depth"])

# **Overfitting check:** if `train_f1` is much higher than `test_f1`, the model memorized the training data.
# A big gap on the decision tree usually means the depth is too large.

best = models[final_name]
pred = best.predict(X_test)
cm = confusion_matrix(y_test, pred)
print(cm)
tn, fp, fn, tp = cm.ravel()
results["confusion_matrix_test"] = {"true_neg": int(tn), "false_pos": int(fp), "false_neg": int(fn), "true_pos": int(tp)}

plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Predicted OK", "Predicted failure"], yticklabels=["Actually OK", "Actually failed"])
plt.title(f"{final_name}: results on the test set")
finish("07_confusion_matrix.png")

# What drives the prediction?
feature_names = list(best.named_steps["prep"].get_feature_names_out())
if final_name == "Logistic regression":
    weights = pd.Series(best.named_steps["model"].coef_[0], index=feature_names)
    title, xlabel = "Logistic regression: effect of each input (scaled)", "Coefficient (positive = more failure)"
else:
    weights = pd.Series(best.named_steps["model"].feature_importances_, index=feature_names)
    title, xlabel = "Decision tree: importance of each input", "Importance"
weights = weights.sort_values()
plt.figure(figsize=(8, 5))
weights.plot(kind="barh", color="#4c72b0")
plt.title(title)
plt.xlabel(xlabel)
finish("08_feature_effects.png")
results["feature_effects"] = weights.round(4).to_dict()

# ## Step 7. Limits, correlation vs causation, and what we recommend
#
# **Correlation is not causation.** The model and the chart show which readings go with failure. They do not prove that changing a reading would prevent a failure.
#
# **Synthetic data.** The UCI page states this dataset is synthetic: it was generated to look like real industrial data. Patterns here may come from the rules used to generate it, so we should not claim they hold in a real factory.
#
# **Class imbalance.** Failures are rare, so accuracy alone is misleading. We compare precision and recall against the baseline.
#
# **Other limits to mention:** one test set only (no repeated experiments), no time order in the rows, small number of rare failure modes, and small inconsistencies between the flags in the source data.
#
# **Recommendation (write after reading your own results):** which readings should a maintenance team watch, and how many false alarms are acceptable for each missed failure?

with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump(results, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("Saved results to", (RESULTS_DIR / "metrics.json").relative_to(ROOT))
print("Saved charts to", FIG_DIR.relative_to(ROOT))

