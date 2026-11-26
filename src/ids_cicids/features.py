import re

import numpy as np
import pandas as pd

LABEL_COLUMN = "Label"
BENIGN_LABEL = "Benign"


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column != LABEL_COLUMN]


def drop_constant_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    constant = [column for column in feature_columns(df) if df[column].nunique(dropna=False) <= 1]
    return df.drop(columns=constant), constant


def binary_target(labels: pd.Series) -> np.ndarray:
    return (labels != BENIGN_LABEL).astype(int).to_numpy()


def api_field_name(column: str) -> str:
    return re.sub(r"\W+", "_", column).strip("_").lower()
