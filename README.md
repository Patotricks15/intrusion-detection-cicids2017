# Network intrusion detection on CIC-IDS2017

Can a classifier tell benign flows from attacks, and which attack type it is, using flow-level features from the CIC-IDS2017 testbed? This project trains an XGBoost model with a logistic regression baseline and serves it with FastAPI.

## Data

CIC-IDS2017 (Kaggle `dhoogla/cicids2017`): 2.31M labelled flows, 78 features, 15 labels (Benign plus 14 attack types). Provenance, file list and cleaning counts are in [`data/README.md`](data/README.md).

Cleaning removes exact duplicates (82,004) and eight constant columns. Identifier columns are absent from this version, so no leakage from IDs, IPs, ports or timestamps. The notebook asserts this.

## Method

- **Sample:** the notebook uses a stratified 100,000-flow sample (every flow of classes under 10,000, the rest sampled proportionally). It splits 80k train and 20k test, stratified by label.
- **Baseline:** logistic regression on standardised features (class-balanced).
- **Main model:** XGBoost, two stages. A binary model gives P(attack). A 15-class model picks the attack type, with the Benign column masked. A flow is an attack if P(attack) ≥ 0.5.
- **Full-data run:** `python -m ids_cicids.train --sample-size 0` trains on all rows. It was not run for this release because the shared host made it impractical (see Limitations).

## Results

Held-out 20k test split from the 100k sample (`reports/metrics.json`, notebook):

| Model | Binary PR-AUC | Binary ROC-AUC | Binary F1 | Macro-F1 (15 classes) | Accuracy |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.9650 | 0.9807 | 0.9038 | 0.7236 | 0.9120 |
| **XGBoost (main)** | **0.9999** | **0.9999** | **0.9976** | **0.9269** | **0.9894** |

Weakest class: **Web Attack - XSS**, recall **0.51** (130 test flows). Web Attack - Brute Force recall is 0.69 (294 flows). The two are mostly confused with each other, as the confusion matrix shows.

Top charts:

![Confusion matrix](reports/figures/confusion_matrix.png)

![Precision-recall curve](reports/figures/pr_curve.png)

![Per-attack-type recall](reports/figures/per_class_recall.png)

Other figures: [class balance](reports/figures/class_balance.png), [top 15 features](reports/figures/feature_importance.png). Protocol, Bwd Packet Length Min and Active Max carry the most gain.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# place the Kaggle Parquet files in data/raw (see data/README.md)
.venv/bin/python -m ids_cicids.train      # writes models/model.joblib and reports/metrics.json
.venv/bin/python -m pytest
.venv/bin/uvicorn ids_cicids.api:create_app --factory --port 8000
```

The notebook is `notebooks/intrusion_detection.py` (jupytext). The executed copy is `notebooks/intrusion_detection.ipynb`.

## API

- `GET /health` returns `{"status": "ok"}`.
- `POST /predict` takes a JSON object with the 69 flow features, keyed by the original CIC column names. It returns `{"attack": bool, "attack_type": str, "probability_attack": float}`. A missing or malformed field returns 422.

The model loads once at startup from `models/model.joblib` (or `IDS_MODEL_PATH`). If the file is missing, startup fails with a clear error.

Example request (a DDoS flow from the dataset):

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @flow.json
# {"attack":true,"attack_type":"DDoS","probability_attack":0.9997443556785583}
```

<details>
<summary><code>flow.json</code></summary>

```json
{
 "Protocol": 6.0,
 "Flow Duration": 1293792.0,
 "Total Fwd Packets": 3.0,
 "Total Backward Packets": 7.0,
 "Fwd Packets Length Total": 26.0,
 "Bwd Packets Length Total": 11607.0,
 "Fwd Packet Length Max": 20.0,
 "Fwd Packet Length Min": 0.0,
 "Fwd Packet Length Mean": 8.6667,
 "Fwd Packet Length Std": 10.2632,
 "Bwd Packet Length Max": 5840.0,
 "Bwd Packet Length Min": 0.0,
 "Bwd Packet Length Mean": 1658.1428,
 "Bwd Packet Length Std": 2137.2971,
 "Flow Bytes/s": 8991.3989,
 "Flow Packets/s": 7.7292,
 "Flow IAT Mean": 143754.6719,
 "Flow IAT Std": 430865.8125,
 "Flow IAT Max": 1292730.0,
 "Flow IAT Min": 2.0,
 "Fwd IAT Total": 747.0,
 "Fwd IAT Mean": 373.5,
 "Fwd IAT Std": 523.9661,
 "Fwd IAT Max": 744.0,
 "Fwd IAT Min": 3.0,
 "Bwd IAT Total": 1293746.0,
 "Bwd IAT Mean": 215624.3281,
 "Bwd IAT Std": 527671.9375,
 "Bwd IAT Max": 1292730.0,
 "Bwd IAT Min": 2.0,
 "Fwd PSH Flags": 0.0,
 "Fwd URG Flags": 0.0,
 "Fwd Header Length": 72.0,
 "Bwd Header Length": 152.0,
 "Fwd Packets/s": 2.3188,
 "Bwd Packets/s": 5.4105,
 "Packet Length Min": 0.0,
 "Packet Length Max": 5840.0,
 "Packet Length Mean": 1057.5454,
 "Packet Length Std": 1853.4375,
 "Packet Length Variance": 3435230.75,
 "FIN Flag Count": 0.0,
 "SYN Flag Count": 0.0,
 "RST Flag Count": 0.0,
 "PSH Flag Count": 1.0,
 "ACK Flag Count": 0.0,
 "URG Flag Count": 0.0,
 "CWE Flag Count": 0.0,
 "ECE Flag Count": 0.0,
 "Down/Up Ratio": 2.0,
 "Avg Packet Size": 1163.3,
 "Avg Fwd Segment Size": 8.6667,
 "Avg Bwd Segment Size": 1658.1428,
 "Subflow Fwd Packets": 3.0,
 "Subflow Fwd Bytes": 26.0,
 "Subflow Bwd Packets": 7.0,
 "Subflow Bwd Bytes": 11607.0,
 "Init Fwd Win Bytes": 8192.0,
 "Init Bwd Win Bytes": 229.0,
 "Fwd Act Data Packets": 2.0,
 "Fwd Seg Size Min": 20.0,
 "Active Mean": 0.0,
 "Active Std": 0.0,
 "Active Max": 0.0,
 "Active Min": 0.0,
 "Idle Mean": 0.0,
 "Idle Std": 0.0,
 "Idle Max": 0.0,
 "Idle Min": 0.0
}
```

</details>

## Limitations

- **Lab-generated traffic.** CIC-IDS2017 comes from a controlled testbed. Results may not transfer to production networks.
- **No time-based split.** The split is random and stratified, so flows from the same attack session can appear in both train and test. Scores are optimistic for deployment.
- **Sample used in the notebook.** The notebook trains on 100k flows. Attack prevalence in that sample is 35.9%, against 15.1% in the full data, so PR-AUC is not directly comparable to a full-data run. The full-data run was not done: the shared host ran at a load of about 40 on 14 cores, which made XGBoost training on 2.2M rows impractical. `train.py` supports it with `--sample-size 0`.
- **Licence unverified.** The Kaggle CLI reported CC-BY-NC-SA-4.0. Verify on the Kaggle page before reuse.
- **Rare classes.** Heartbleed (2 test flows), SQL injection (4) and Infiltration (7) have tiny test supports, so their recall is very noisy.
