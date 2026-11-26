# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Network intrusion detection on CIC-IDS2017
#
# **Question.** Can flow-level features from CIC-IDS2017 separate benign traffic from attacks (binary), and identify the attack type (multiclass)?
#
# **Data.** Kaggle `dhoogla/cicids2017`: eight Parquet files, one per capture day, with 78 flow features and a `Label` column. See `data/README.md` for provenance.
#
# **Method.** Clean the data, take a documented stratified sample, split 80/20 stratified on the label, and compare a logistic regression baseline on standardised features with an XGBoost model. The binary task is BENIGN vs attack. The multiclass task predicts the attack type.
#
# The notebook trains on a 100,000-row stratified sample rather than all ~2.2M cleaned rows. The reason is compute on a shared machine. The training script `python -m ids_cicids.train` can run the full data with `--sample-size 0`, but this notebook does not depend on it.

# %% [markdown]
# ## 1. Setup

# %%
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ids_cicids.data import clean, load_raw, sample_for_modeling, split_train_test
from ids_cicids.features import BENIGN_LABEL, LABEL_COLUMN, binary_target, feature_columns
from ids_cicids.train import DEFAULT_SAMPLE_SIZE, binary_metrics, combine, fit_bundle, multiclass_metrics, predict_attack

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
SAMPLE_ROWS = DEFAULT_SAMPLE_SIZE

# %% [markdown]
# ## 2. Load and clean
#
# Cleaning steps, in order: normalise mojibake labels (`Web Attack \ufffd XSS` becomes `Web Attack - XSS`); replace infinite values with NaN; drop rows with any NaN; drop exact duplicate rows; drop constant columns. Duplicates are removed before splitting so identical flows cannot appear in both train and test.

# %%
cleaned, report = clean(load_raw())
print(f"Rows loaded: {report.rows_in:,}")
print(f"Labels normalised: {report.labels_normalized:,}")
print(f"Infinite values replaced with NaN: {report.infinite_values_replaced:,}")
print(f"Rows dropped for NaN (after inf replacement): {report.rows_dropped_nan:,}")
print(f"Exact duplicate rows dropped: {report.duplicate_rows_dropped:,}")
print(f"Constant columns dropped ({len(report.constant_columns_dropped)}): {report.constant_columns_dropped}")
print(f"Rows after cleaning: {report.rows_out:,}")
display(pd.Series(asdict(report), name="value").astype(str).to_frame())

# %% [markdown]
# ### Identifier columns
#
# This release has no Flow ID, IP, port or timestamp columns. The check below asserts that, so the model uses only the flow-statistics features. Without a time-based split, the random split can leak temporal patterns. That is listed in the README limitations.

# %%
identifier_hints = ["Flow ID", "Source IP", "Destination IP", "Source Port", "Destination Port", "Timestamp"]
present = [column for column in cleaned.columns if any(hint.lower() in column.lower() for hint in identifier_hints)]
assert not present, f"Identifier-like columns found: {present}"
features = feature_columns(cleaned)
print(f"Model features: {len(features)}")

# %% [markdown]
# ## 3. Class balance

# %%
class_counts = cleaned[LABEL_COLUMN].value_counts().sort_values()
attack_share = 1 - class_counts.loc[BENIGN_LABEL] / class_counts.sum()
print(f"Attack share of cleaned data: {attack_share:.2%}")
display(class_counts.to_frame("flows"))

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(class_counts.index, class_counts.values, color="steelblue")
ax.set_xscale("log")
ax.set(xlabel="Flows (log scale)", title="Class balance after cleaning (full dataset)")
fig.savefig(FIG_DIR / "class_balance.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Stratified sample and split
#
# The sample keeps every row of classes with fewer than 10,000 flows, so rare attacks (Heartbleed, Infiltration, SQL injection) are not lost. The larger classes are stratified-sampled to fill the 100,000-row budget. Attack prevalence in the sample is therefore higher than in the full data. PR-AUC depends on prevalence, so compare models within this sample only.

# %%
sample = sample_for_modeling(cleaned, SAMPLE_ROWS)
train, test = split_train_test(sample)
print(f"Sample rows: {len(sample):,} (train {len(train):,}, test {len(test):,})")
print(f"Attack prevalence: full data {attack_share:.2%}, sample {1 - (sample[LABEL_COLUMN] == BENIGN_LABEL).mean():.2%}")
display(
    pd.DataFrame(
        {"full data": class_counts, "sample": sample[LABEL_COLUMN].value_counts(), "test": test[LABEL_COLUMN].value_counts()}
    ).fillna(0).astype(int).sort_values("full data", ascending=False)
)

y_test_binary = binary_target(test[LABEL_COLUMN])

# %% [markdown]
# ## 5. Baseline: logistic regression on standardised features

# %%
lr_binary = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
lr_binary.fit(train[features], binary_target(train[LABEL_COLUMN]))
lr_multi = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
lr_multi.fit(train[features], train[LABEL_COLUMN])

p_lr = lr_binary.predict_proba(test[features])[:, 1]
lr_attack_type = combine(p_lr, lr_multi.predict_proba(test[features]), list(lr_multi.classes_))

# %% [markdown]
# ## 6. Main model: XGBoost
#
# Hyperparameters were fixed before evaluation and not tuned on the test split. Both models use balanced sample weights, because the attack classes are small.

# %%
bundle = fit_bundle(train, features)
p_xgb, xgb_attack_type = predict_attack(bundle, test)

# %% [markdown]
# ## 7. Results
#
# Multiclass predictions use the same two-stage rule as the API. A flow is labelled as an attack when its attack probability is at least 0.5, and the attack type is then the most probable non-benign class.

# %%
def summarise(p_attack, attack_type) -> dict[str, float]:
    binary = binary_metrics(y_test_binary, p_attack)
    multi = multiclass_metrics(test[LABEL_COLUMN], attack_type)
    return {
        "binary PR-AUC": binary["pr_auc"],
        "binary ROC-AUC": binary["roc_auc"],
        "binary F1": binary["f1"],
        "multiclass macro-F1": multi["macro_f1"],
        "multiclass accuracy": multi["accuracy"],
    }


results = pd.DataFrame(
    {
        "Logistic regression (baseline)": summarise(p_lr, lr_attack_type),
        "XGBoost (main)": summarise(p_xgb, xgb_attack_type),
    }
).T
display(results.round(4))

xgb_multi = multiclass_metrics(test[LABEL_COLUMN], xgb_attack_type)
per_class = (
    pd.DataFrame({"recall": xgb_multi["per_class_recall"], "support": xgb_multi["per_class_support"]})
    .sort_values("recall")
)
print("Weakest attack types by recall (XGBoost):")
display(per_class.head(5).round(4))

# %% [markdown]
# ## 8. Confusion matrix (multiclass, row-normalised)

# %%
classes = bundle["classes"]
cm = confusion_matrix(test[LABEL_COLUMN], xgb_attack_type, labels=classes, normalize="true")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(cm, annot=True, fmt=".2f", annot_kws={"size": 7}, cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
ax.set(xlabel="Predicted", ylabel="True", title="XGBoost multiclass confusion matrix (row-normalised)")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Precision-recall curve (binary)

# %%
precision_xgb, recall_xgb, _ = precision_recall_curve(y_test_binary, p_xgb)
precision_lr, recall_lr, _ = precision_recall_curve(y_test_binary, p_lr)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(recall_xgb, precision_xgb, label=f"XGBoost (PR-AUC {average_precision_score(y_test_binary, p_xgb):.4f})")
ax.plot(recall_lr, precision_lr, label=f"Logistic regression (PR-AUC {average_precision_score(y_test_binary, p_lr):.4f})")
ax.axhline(y_test_binary.mean(), ls="--", color="grey", label=f"No skill (prevalence {y_test_binary.mean():.3f})")
ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02), title="Binary attack detection: precision-recall")
ax.legend(loc="lower left")
fig.savefig(FIG_DIR / "pr_curve.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Feature importance (top 15, binary XGBoost, gain)

# %%
importance = pd.Series(bundle["binary"].feature_importances_, index=features).sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 6))
importance.iloc[::-1].plot.barh(ax=ax, color="steelblue")
ax.set(xlabel="Gain importance", title="Top 15 features (binary XGBoost)")
fig.savefig(FIG_DIR / "feature_importance.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 11. Per-attack-type recall

# %%
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(per_class.index, per_class["recall"], color="steelblue")
for bar, support in zip(bars, per_class["support"]):
    ax.text(min(bar.get_width() + 0.01, 1.0), bar.get_y() + bar.get_height() / 2, f"n={support}", va="center", fontsize=8)
ax.set(xlim=(0, 1.1), xlabel="Recall", title="Per-attack-type recall (XGBoost, test split)")
fig.savefig(FIG_DIR / "per_class_recall.png", dpi=120, bbox_inches="tight")
plt.show()
