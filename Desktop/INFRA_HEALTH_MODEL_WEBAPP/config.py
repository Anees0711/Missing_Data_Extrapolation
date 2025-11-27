from pathlib import Path

CSV_PATH = Path("dataset/_infra_model_dataset_halving_fixed2.csv")

ID_COL = "imei"
TARGET_COL = "Remaining_Days"

RANDOM_STATE = 42
TEST_SIZE = 0.25
ROLL_WINDOW = 3

REQUIRED_FEATURES = [
    "cum_events",
    "cum_pir_events",
    "cum_hooktime",
    "cum_count_hooktime",
    "cum_lastconnectionduration",
    "cum_count_lastconnectionduration",
    "cum_imuwakeupcount",
    "cum_rawfifo",
    "cum_event_severity1",
    "cum_event_severity2",
    "cum_event_severity3",
    "cum_beacon_detected",
]

ARTIFACT_DIR = Path("artifacts_rf")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACT_DIR / "rf_model.pkl"
SCALER_PATH = ARTIFACT_DIR / "scaler.pkl"
MEDIANS_PATH = ARTIFACT_DIR / "medians.pkl"
BOUNDS_PATH = ARTIFACT_DIR / "winsor_bounds.pkl"
META_PATH = ARTIFACT_DIR / "meta.pkl"

BUNDLE_MODEL_PATH = ARTIFACT_DIR / "infra_rul_model.pkl"