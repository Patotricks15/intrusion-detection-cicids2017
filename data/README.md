# Data provenance

- **Source:** Kaggle dataset `dhoogla/cicids2017` (CIC-IDS2017, "no-metadata" Parquet version).
- **Download command:** `kaggle datasets download -d dhoogla/cicids2017 -p data/raw --unzip`
- **Date read:** 2026-11-26
- **Licence:** the Kaggle CLI printed `License(s): CC-BY-NC-SA-4.0`. Verify on the Kaggle page before any reuse, since non-commercial terms may apply.
- **Original dataset:** Sharafaldin, Lashkari and Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization" (ICISSP 2018), Canadian Institute for Cybersecurity.

## Files (`data/raw/`, git-ignored)

| File | Captured day |
|---|---|
| `Benign-Monday-no-metadata.parquet` | Monday |
| `Bruteforce-Tuesday-no-metadata.parquet` | Tuesday |
| `DoS-Wednesday-no-metadata.parquet` | Wednesday |
| `WebAttacks-Thursday-no-metadata.parquet` | Thursday |
| `Infiltration-Thursday-no-metadata.parquet` | Thursday |
| `Botnet-Friday-no-metadata.parquet` | Friday |
| `Portscan-Friday-no-metadata.parquet` | Friday |
| `DDoS-Friday-no-metadata.parquet` | Friday |

Total: 2,313,810 rows, 78 flow features plus the `Label` column. The version has no identifier columns (Flow ID, IPs, ports, timestamps).

## Cleaning steps (`ids_cicids.data.clean`)

Counts are from the executed notebook on the full dataset.

| Step | Count |
|---|---|
| Rows loaded | 2,313,810 |
| Labels normalised (replacement character in "Web Attack" labels) | 2,143 |
| Infinite values replaced with NaN | 0 |
| Rows dropped for NaN | 0 |
| Exact duplicate rows dropped | 82,004 |
| Constant columns dropped | 8 (`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd/Bwd Avg Bytes/Bulk`, `Fwd/Bwd Avg Packets/Bulk`, `Fwd/Bwd Avg Bulk Rate`) |
| Rows after cleaning | 2,231,806 |
| Features used by the model | 69 |

The code handles infinite values and NaNs, but this version of the data contains none.
