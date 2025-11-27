# INFRA_HEALTH_MODEL_WEBAPP

Infra Remaining Life **web application + API** for _Infra_ Check'in devices.

This project bundles:

- A trained **RandomForest regression model** that predicts remaining battery life (in days) for Infra devices.
- A **Streamlit UI** to upload a CSV and inspect predictions.
- A **FastAPI service** for programmatic predictions.
- An **Azure ML–compatible entrypoint** (`core.InfraRULPredictor`) with a bundled model.

All predictions are based on **daily cumulative telemetry** per device.

---

## 1. Repository structure

```text
INFRA_HEALTH_MODEL_WEBAPP/
├── api.py                      # FastAPI app (file upload → JSON predictions)
├── artifacts_rf/               # Trained model + preprocessing artifacts
│   ├── rf_model.pkl
│   ├── scaler.pkl
│   ├── medians.pkl
│   ├── winsor_bounds.pkl
│   ├── meta.pkl
│   └── infra_rul_model.pkl     # Bundled InfraRULPredictor for Azure ML
├── config.py                   # Paths, column names, constants
├── core.py                     # AzureML entrypoint + InfraRULPredictor class
├── dataset/
│   └── _infra_model_dataset_halving_fixed2.csv
├── features.py                 # Feature engineering utilities
├── model_bundle.py             # Dataclass + wrapper for the RUL model
├── requirements.txt            # Python dependencies
├── streamlit.py                # Streamlit app to run predictions interactively
└── train.py                    # Offline training script (rebuild model & artifacts)



2. Dataset and columns

The training dataset is stored in:
dataset/_infra_model_dataset_halving_fixed2.csv


| Column name  | Type  | Description                                                                                  

| `imei`       | int64 | **Device identifier**

| `Service_days`  | int64 | **Remaining service life in days**, counting down to 0 at the end of the cycle. For each IMEI, values are expected to be **monotonically decreasing** from a maximum down to `0`.

| `cum_events` | int64 | **Cumulative count of device events excluding PIR events** (any event type) since the start of the cycle. This is a non-decreasing counter. 

| `cum_pir_events` | int64 | **Cumulative count of PIR (motion) events** detected by the Infra PIR sensor. Non-decreasing over the life of the device. 

| `cum_hooktime` | int64 | **Cumulative connection “hook time”**: aggregated time spent in network search (e.g. seconds or ms) since the start of the cycle till end. Non-decreasing.  

| `cum_count_hooktime` | int64 | **Cumulative number of hooktime measurements** (how many times a hooktime event was recorded). Non-decreasing.     
                                                            
| `cum_lastconnectionduration`       | int64 | **Cumulative sum of last-connection durations** (Device connected with network count) over the cycle. Non-decreasing.

| `cum_count_lastconnectionduration` | int64 | **Cumulative number of last-connection duration samples** recorded. Non-decreasing.    

| `cum_imuwakeupcount`               | int64 | **Cumulative count of IMU wakeups** (accelerometer / motion sensor wake-up events) since the cycle start. 
Non-decreasing.

| `cum_rawfifo`                      | int64 | **Cumulative raw FIFO frames** captured from the IMU (buffered motion data). Non-decreasing.

| `cum_event_severity1`              | int64 | **Cumulative number of low-severity events** (device saved the data on dashboard). Non-decreasing.

| `cum_event_severity2`              | int64 | **Cumulative number of medium-severity events**(Device sends the data on real time)  Non-decreasing.  

| `cum_event_severity3`              | int64 | **Cumulative number of intrusion events**(Device found the real intrusions) Non-decreasing.      

| `cum_beacon_detected`              | int64 | **Cumulative beacon detection events** (Badge associated with the device). Non-decreasing.    


Target column used by the model

Internally, the model uses:

Remaining_Days (defined in code as TARGET_COL).

Remaining_Days is derived from Service_days or Predicted_Days:

If Remaining_Days is not present, the training code reconstructs it as a monotonic countdown target per IMEI, using the maximum days in each cycle and a cumulative index.

Semantically, it represents the remaining useful life (RUL) in days.

During inference on new data, Remaining_Days is not required in the input; the model sets it to 0 or ignores it as needed.


3. Feature engineering (high-level)

The features.py module transforms raw daily data into a richer feature set:

Cumulative clean-up

Enforces monotonic non-decreasing behaviour for all cum_* columns per IMEI.

Connection quality features

conn_success_ratio = cum_lastconnectionduration / (cum_hooktime + 1)
Approximates how “successful” connections are relative to the radio hook effort.

Normalized progress features
For each cumulative column:

c_norm_run = c / cummax(c per IMEI)
Then aggregate:

norm_progress_mean, norm_progress_min, norm_progress_max, norm_remaining_proxy.

Burden vs stage interaction

burden_stage_interaction = (1 - conn_success_ratio) * (1 - norm_remaining_proxy)
Penalises heavy connection burden late in life.

Age features

age_day: running index of days since the start of the cycle (0, 1, 2, …).

age_day_norm: normalized age within the cycle (0→start, 1→end).

cycle_progress: similar normalized position within the life cycle.

Lag-based deltas and ratios (for base features + required cum features)

col_lagdelta = day-to-day change of col.

col_lagdelta_ratio = relative change vs previous value.

Rolling window features

col_lagdelta_roll<ROLL_WINDOW> = rolling mean of day-to-day changes over a short window (default 3 days).

Cross-ratios
Examples:

cum_events_per_cum_hooktime

cum_pir_events_per_cum_events

cum_event_severity2_per_cum_event_severity1

All numeric features (except ID and target) end up in feature_cols, which is used to train and run the model.


4. Model training (train.py)
4.1. Dependencies

Install dependencies:

pip install -r requirements.txt
# or
pip install numpy pandas scikit-learn joblib streamlit fastapi uvicorn python-multipart


4.2. Running the training script

From the INFRA_HEALTH_MODEL_WEBAPP directory:
python train.py


This will:

1. Load dataset/_infra_model_dataset_halving_fixed2.csv.

2. Build the target Remaining_Days if needed.

3. Apply feature engineering (compute_features from features.py).

4. Split data into train/test by IMEI using GroupShuffleSplit.

5. Compute medians and IQR-based winsorization bounds.

6. Standardize features with a StandardScaler.

7. Train a RandomForestRegressor with:

   Device-balanced sample weights (each IMEI contributes equally).

8. Evaluate metrics (MAE, RMSE, R²) and show a table:

   Actual vs predicted remaining days for the latest row per IMEI.

9. Save artifacts into artifacts_rf/:

   rf_model.pkl, scaler.pkl, medians.pkl, winsor_bounds.pkl, meta.pkl

   infra_rul_model.pkl (bundled InfraRULModel / InfraRULPredictor for serving).

5. FastAPI service (api.py)
5.1. Start the API
    uvicorn api:app --reload

5.2. /predict endpoint

    Method: POST

    Input: a CSV file (multipart upload) with at least the columns described in Section 2.

    Output: JSON with:

    {
  "n_rows": <int>,
  "predictions": [
    {
      "pred_remaining_cont": <float>,   // continuous RUL in days
      "pred_remaining_round": <int>     // rounded RUL in days
    },
    ...
  ]
}


6. Streamlit app (streamlit.py)
6.1. Run the app
    streamlit run streamlit.py


The UI lets you:

    Upload a CSV with the Infra daily data columns.

    Inspect the parsed dataset.

    See per-row RUL predictions.

    (If imei and Service_days are present) see a summary of predictions on the latest row per IMEI.


7. Azure ML integration (core.py)

core.py exposes:

    InfraRULPredictor class for in-process predictions.

    init() / run() functions for Azure ML online endpoints.

The bundled model file expected by Azure ML is:
    artifacts_rf/infra_rul_model.pkl

