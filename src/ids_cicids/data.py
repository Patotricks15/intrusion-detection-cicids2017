from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ids_cicids.features import LABEL_COLUMN, drop_constant_columns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SEED = 42
SMALL_CLASS_SIZE = 10_000


@dataclass
class CleaningReport:
    rows_in: int = 0
    labels_normalized: int = 0
    infinite_values_replaced: int = 0
    rows_dropped_nan: int = 0
    duplicate_rows_dropped: int = 0
    constant_columns_dropped: list[str] = field(default_factory=list)
    rows_out: int = 0


def normalize_label(label: str) -> str:
    return " ".join(label.replace("\ufffd", "-").split())


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {raw_dir}. See data/README.md for download steps.")
    return pd.concat((pd.read_parquet(file) for file in files), ignore_index=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    report = CleaningReport(rows_in=len(raw))
    df = raw.copy()

    labels = df[LABEL_COLUMN].map(normalize_label)
    report.labels_normalized = int((labels != df[LABEL_COLUMN]).sum())
    df[LABEL_COLUMN] = labels

    numeric = df.select_dtypes("number")
    report.infinite_values_replaced = int(sum(np.isinf(numeric[column]).sum() for column in numeric.columns))
    df = df.replace([np.inf, -np.inf], np.nan)

    missing = df.isna().any(axis=1)
    report.rows_dropped_nan = int(missing.sum())
    df = df[~missing]

    duplicated = df.duplicated()
    report.duplicate_rows_dropped = int(duplicated.sum())
    df = df[~duplicated]

    df, constant = drop_constant_columns(df)
    report.constant_columns_dropped = constant
    report.rows_out = len(df)
    return df.reset_index(drop=True), report


def sample_for_modeling(df: pd.DataFrame, n_rows: int | None, seed: int = SEED) -> pd.DataFrame:
    """Keep every row of small classes and stratify-sample the large classes to fill n_rows."""
    if n_rows is None or n_rows >= len(df):
        return df
    counts = df[LABEL_COLUMN].value_counts()
    small_labels = counts[counts < SMALL_CLASS_SIZE].index
    is_small = df[LABEL_COLUMN].isin(small_labels)
    kept = df[is_small]
    large = df[~is_small]
    large_sample, _ = train_test_split(
        large, train_size=n_rows - len(kept), stratify=large[LABEL_COLUMN], random_state=seed
    )
    return pd.concat([kept, large_sample]).sample(frac=1, random_state=seed).reset_index(drop=True)


def split_train_test(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(df, test_size=test_size, stratify=df[LABEL_COLUMN], random_state=seed)
    return train, test
