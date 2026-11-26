import numpy as np
import pandas as pd

from ids_cicids.data import clean, normalize_label
from ids_cicids.features import binary_target


def make_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Flow Duration": [1.0, np.inf, 3.0, 4.0, 4.0, np.nan],
            "Packets": [1, 2, 3, 4, 4, 6],
            "Constant": [0, 0, 0, 0, 0, 0],
            "Label": ["Benign", "DDoS", "Web Attack \ufffd XSS", "Benign", "Benign", "PortScan"],
        }
    )


def test_clean_removes_inf_and_nan_rows_and_reports_counts():
    cleaned, report = clean(make_raw())

    assert report.rows_in == 6
    assert report.infinite_values_replaced == 1
    assert report.rows_dropped_nan == 2
    assert report.duplicate_rows_dropped == 1
    assert report.constant_columns_dropped == ["Constant"]
    assert report.labels_normalized == 1
    assert report.rows_out == len(cleaned) == 3
    assert not cleaned.isna().any().any()
    assert np.isfinite(cleaned["Flow Duration"]).all()


def test_label_mapping_normalises_labels_and_binarises_benign():
    assert normalize_label("Web Attack \ufffd Brute Force") == "Web Attack - Brute Force"
    assert binary_target(pd.Series(["Benign", "DDoS", "Web Attack - XSS"])).tolist() == [0, 1, 1]
