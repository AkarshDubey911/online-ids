# Online Machine Learning Intrusion Detection System

An educational, single-machine demo of incremental intrusion detection. The program scores each flow, records the result, then updates the model with its label (prequential test-then-train). It does not capture packets or inspect live networks.

## Architecture

```text
CSV files / generated stream
        ↓
ids.data: chronological loader + synthetic concept-shift stream
        ↓
ids.preprocessing: missing-value handling, stable categorical hashing, running scaling
        ↓
ids.models: River Hoeffding Tree, Hoeffding Adaptive Tree, ARF, Logistic Regression
        ↓
ids.stream: predict → evaluate / ADWIN → learn with attack weighting
        ↓
app.py: Streamlit metrics, traffic table, alerts, drift events
```

```text
.
├── app.py                 # interactive Streamlit dashboard
├── ids/
│   ├── data.py            # CIC CSV reader and generated stream
│   ├── preprocessing.py   # causal online preprocessing
│   ├── models.py          # River models and prequential metrics
│   ├── stream.py          # per-record orchestration
│   └── evaluation.py      # fixed chronological batch RF reference
├── requirements.txt
└── README.md
```

## Why CIC-IDS2017?

CIC-IDS2017 is a widely used, labeled flow dataset with benign traffic and multiple attack families (including DoS, brute force, botnet, and port scans). Its CSV flow features make it practical for a student project without processing raw packet captures. Its timestamps support time-ordered evaluation. The original collection has known limitations (lab-generated traffic and a dated environment), so results should not be treated as production security guarantees.

## Setup and run

1. Install Python 3.10 or newer.
2. In this folder, create an environment and install packages:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   py -m pip install -r requirements.txt
   ```

3. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

4. Select **Generated demo** and click **Run demo stream**. The synthetic stream switches from benign/DoS/PortScan patterns to include Bot traffic around 62% of the way through.
5. For real dataset records, choose **CIC-IDS2017 CSV files**, upload one or more labeled flow CSVs, choose a record limit, and process them. CIC files often have a `Label` column and `Timestamp`; the app sorts timestamped rows before processing.

## What the code does

- **Data:** `ids.data.load_csvs` trims headers, finds the label, and sorts by timestamp when available. `demo_stream` makes seeded example traffic and a mid-stream attack-family change. CSV upload uses the same label/timestamp convention.
- **Preprocessing:** labels are excluded from features; invalid/missing numeric values are skipped (the River scaler starts unseen features at neutral values); non-numeric values are mapped to stable numeric hashes. River's running standard scaler uses only current and past feature observations, never future rows.
- **Online models:** four River classifiers are compared: Hoeffding Tree, Hoeffding Adaptive Tree, Adaptive Random Forest (five trees), and Logistic Regression. The adaptive tree and forest have built-in adaptation. An ADWIN detector watches each model's prequential errors and raises drift events.
- **Evaluation:** each row is predicted before its label is used in learning. Running accuracy, precision, recall, F1, ROC-AUC, false positive rate, rolling error, and prediction latency are recorded. A conventional Random Forest fits only once on the first 70% of rows and scores the final 30%, providing a chronological fixed-model reference. Since this UI processes a replayed stream, latency measures local scoring time, not network-to-alert time.
- **Imbalance:** attack examples are passed to `learn_one` with a configurable weight (default 3×). This is a simple cost-sensitive baseline, not a universal optimum.

## Reading the dashboard

Use F1 and recall together: recall shows what share of attacks were caught, while precision shows how many alerts were actually attacks. False positive rate shows the benign flows incorrectly alerted. ROC-AUC uses attack probability scores. Window error reacts faster to recent changes than cumulative scores. A drift event means ADWIN found a change in the error stream; it does not prove a specific attack caused it. Detection latency is reported in milliseconds per local prediction.

Synthetic traffic is deliberately simple and should only confirm that the pipeline runs. For meaningful results, upload time-ordered CIC-IDS2017 files and review metrics per attack family. A full CIC-IDS2017 download is not bundled in this project.

## Extensions

- Use Kafka or another message broker to feed flows from a monitored, authorized lab sensor.
- Add a time-aware windowed report by attack family and threshold calibration on a separate validation period.
- Add a batch Random Forest benchmark trained on an earlier time slice and tested on later rows; do not let future labels enter online model state.
- Add online anomaly detection (River Half-Space Trees), model persistence, alert delivery, and explainability suited to streaming data.
- Explore federated learning across consenting lab sites while limiting shared data.
