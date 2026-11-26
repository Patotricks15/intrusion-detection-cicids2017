import argparse
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ids_cicids.data import PROJECT_ROOT, RAW_DIR, SEED, clean, load_raw, sample_for_modeling, split_train_test
from ids_cicids.features import BENIGN_LABEL, LABEL_COLUMN, binary_target, feature_columns

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
DEFAULT_SAMPLE_SIZE = 100_000
ATTACK_THRESHOLD = 0.5
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.2,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "max_bin": 128,
    "tree_method": "hist",
    "n_jobs": 4,
    "random_state": SEED,
}


def fit_bundle(train: pd.DataFrame, features: list[str], params: dict | None = None) -> dict:
    settings = {**XGB_PARAMS, **(params or {})}
    labels = train[LABEL_COLUMN]
    classes = sorted(labels.unique())
    X = train[features]

    y_binary = binary_target(labels)
    binary = XGBClassifier(objective="binary:logistic", eval_metric="aucpr", **settings)
    binary.fit(X, y_binary, sample_weight=compute_sample_weight("balanced", y_binary))

    y_multi = pd.Categorical(labels, categories=classes).codes
    multi = XGBClassifier(eval_metric="mlogloss", **settings)
    multi.fit(X, y_multi, sample_weight=compute_sample_weight("balanced", y_multi))

    return {"features": list(features), "classes": list(classes), "binary": binary, "multiclass": multi}


def combine(p_attack: np.ndarray, multi_proba: np.ndarray, classes: list[str]) -> np.ndarray:
    class_array = np.asarray(classes)
    scores = multi_proba.copy()
    scores[:, class_array == BENIGN_LABEL] = -1.0
    best_attack = class_array[scores.argmax(axis=1)]
    return np.where(p_attack >= ATTACK_THRESHOLD, best_attack, BENIGN_LABEL)


def predict_attack(bundle: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = X[bundle["features"]]
    p_attack = bundle["binary"].predict_proba(X)[:, 1]
    attack_type = combine(p_attack, bundle["multiclass"].predict_proba(X), bundle["classes"])
    return p_attack, attack_type


def binary_metrics(y_true: np.ndarray, p_attack: np.ndarray) -> dict[str, float]:
    y_pred = (p_attack >= ATTACK_THRESHOLD).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {
        "pr_auc": float(average_precision_score(y_true, p_attack)),
        "roc_auc": float(roc_auc_score(y_true, p_attack)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def multiclass_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    labels = sorted(set(y_true))
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_recall": {label: float(report[label]["recall"]) for label in labels},
        "per_class_support": {label: int(report[label]["support"]) for label in labels},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the CIC-IDS2017 XGBoost detector.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Stratified sample size for training; 0 uses all cleaned rows.",
    )
    args = parser.parse_args(argv)

    cleaned, report = clean(load_raw(args.raw_dir))
    features = feature_columns(cleaned)
    sample = sample_for_modeling(cleaned, None if args.sample_size == 0 else args.sample_size)
    train, test = split_train_test(sample)

    bundle = fit_bundle(train, features)
    p_attack, attack_type = predict_attack(bundle, test)

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_path)
    metrics = {
        "sample_rows": len(sample),
        "train_rows": len(train),
        "test_rows": len(test),
        "features": len(features),
        "cleaning": asdict(report),
        "binary": binary_metrics(binary_target(test[LABEL_COLUMN]), p_attack),
        "multiclass": multiclass_metrics(test[LABEL_COLUMN], attack_type),
    }
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"binary": metrics["binary"], "macro_f1": metrics["multiclass"]["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
