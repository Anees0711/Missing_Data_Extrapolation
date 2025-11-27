import os, sys, types, importlib, json, traceback
from typing import List, Tuple, Any

import numpy as np
import pandas as pd
import joblib


ID_COL = "imei"
TARGET_COL = "Remaining_Days"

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

MODEL_FILE_NAME = "infra_rul_model.pkl"



def _install_numpy2_aliases():
    """
    Map 'numpy._core' to 'numpy.core' so that pickles created with NumPy 2.x
    can be loaded under NumPy 1.x runtimes.
    """
    try:
        np_core = importlib.import_module("numpy.core")
        sys.modules.setdefault("numpy._core", np_core)
        for sub in [
            "multiarray",
            "umath",
            "_multiarray_umath",
            "numeric",
            "fromnumeric",
            "arrayprint",
        ]:
            try:
                sys.modules[f"numpy._core.{sub}"] = importlib.import_module(
                    f"numpy.core.{sub}"
                )
            except Exception:
                pass
    except Exception:
        
        pass


_install_numpy2_aliases()
np.seterr(all="ignore")


def winsorize_by_bounds(X: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> pd.DataFrame:
    """
    Clip each column between lo[c] and hi[c].
    """
    Xw = X.copy()
    for c in Xw.columns:
        lb = float(lo[c]); ub = float(hi[c])
        if lb > ub:
            lb, ub = ub, lb
        Xw[c] = Xw[c].clip(lower=lb, upper=ub)
    return Xw


def clip_round_days(arr, y_cap=None, as_int=True):
    """
    Clamp days to [0, y_cap] and optionally round to nearest int.
    """
    a = np.asarray(arr, dtype=float)
    a = np.maximum(a, 0.0)
    if y_cap is not None and y_cap > 0:
        a = np.minimum(a, y_cap)
    if as_int:
        a = np.floor(a + 0.5).astype(int)
    return a


def compute_features(
    df: pd.DataFrame,
    for_inference: bool = False,
    required_features: List[str] = REQUIRED_FEATURES,
    roll_window: int = ROLL_WINDOW,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Full feature pipeline used for training and inference.

    Returns:
      df (with all engineered columns)
      feature_cols (ordered list used for model)

    If for_inference=True:
      - skips strict requirement for Predicted_Days/Service_days
      - creates placeholder TARGET_COL/Predicted_Days if missing
    """

    df = df.copy()

    if ID_COL not in df.columns:
        raise ValueError(f"Expected a device id column named '{ID_COL}'.")

    
    if "Service_days" in df.columns:
        df["Service_days"] = pd.to_numeric(df["Service_days"], errors="coerce")
        df = df.sort_values([ID_COL, "Service_days"], ascending=[True, False]).reset_index(drop=True)
    else:
        df = df.sort_values([ID_COL]).reset_index(drop=True)

   
    if "Predicted_Days" not in df.columns:
        if "Service_days" in df.columns:
            df["Predicted_Days"] = df.groupby(ID_COL)["Service_days"].transform("max")
        else:
            if for_inference:
                df["Predicted_Days"] = 0.0
            else:
                raise ValueError("Expected 'Predicted_Days' or 'Service_days' to build Remaining_Days.")


    if TARGET_COL not in df.columns:
        if for_inference:
            df[TARGET_COL] = 0.0
        else:
            df[TARGET_COL] = (
                df.groupby(ID_COL)["Predicted_Days"].transform("max")
                - df.groupby(ID_COL).cumcount()
            )
    else:
        df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").fillna(0.0)

    
    for col in required_features:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    
    cum_cols = [
        c for c in df.columns
        if c.startswith("cum_") and c not in [TARGET_COL, "Predicted_Days"]
    ]
    df[cum_cols] = df.groupby(ID_COL)[cum_cols].cummax()

  
    if "cum_hooktime" in df.columns and "cum_lastconnectionduration" in df.columns:
        df["conn_success_ratio"] = (
            df["cum_lastconnectionduration"].astype(float) /
            (df["cum_hooktime"].astype(float) + 1.0)
        )
    else:
        df["conn_success_ratio"] = 0.0

    
    for c in cum_cols:
        run_max = df.groupby(ID_COL)[c].cummax().replace(0.0, 1.0)
        df[c + "_norm_run"] = df[c].astype(float) / run_max.astype(float)

    norm_cols = [c + "_norm_run" for c in cum_cols if c + "_norm_run" in df.columns]

    df["norm_progress_mean"] = df[norm_cols].mean(axis=1)
    df["norm_progress_min"]  = df[norm_cols].min(axis=1)
    df["norm_progress_max"]  = df[norm_cols].max(axis=1)
    df["norm_remaining_proxy"] = 1.0 - df["norm_progress_mean"]

    df["burden_stage_interaction"] = (
        (1.0 - df["conn_success_ratio"].astype(float)) *
        (1.0 - df["norm_remaining_proxy"].astype(float))
    )

   
    df["age_day"] = df.groupby(ID_COL).cumcount(ascending=True)
    max_age = df.groupby(ID_COL)["age_day"].transform("max").replace(0.0, 1.0)
    df["age_day_norm"] = df["age_day"].astype(float) / (max_age.astype(float) + 1.0)

   
    df = df.sort_values([ID_COL, TARGET_COL], ascending=[True, False]).reset_index(drop=True)

    
    num_cols = [
        c for c in df.columns
        if c not in [ID_COL, TARGET_COL, "Predicted_Days", "Service_days"]
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    base_feature_cols = sorted(set(num_cols).union(required_features))

    lagdelta_cols, dratio_cols, roll_cols, xratio_cols = [], [], [], []

   
    for col in base_feature_cols:
        prev = df.groupby(ID_COL)[col].shift(1)
        dname = col + "_lagdelta"
        df[dname] = (df[col] - prev).fillna(0.0).astype(float)
        lagdelta_cols.append(dname)

 
    for col in base_feature_cols:
        prev = df.groupby(ID_COL)[col].shift(1).astype(float)
        denom = (prev.abs() + 1.0).replace(0.0, 1.0)
        rname = col + "_lagdelta_ratio"
        df[rname] = df[col + "_lagdelta"].astype(float) / denom
        dratio_cols.append(rname)

   
    for col in base_feature_cols:
        dcol = col + "_lagdelta"
        rname = col + f"_lagdelta_roll{roll_window}"
        df[rname] = (
            df.groupby(ID_COL, group_keys=False)[dcol]
              .apply(lambda s: s.rolling(window=roll_window, min_periods=1).mean())
              .astype(float)
        )
        roll_cols.append(rname)


    for num, den in [
        ("cum_events","cum_hooktime"),
        ("cum_pir_events","cum_events"),
        ("cum_event_severity2","cum_event_severity1")
    ]:
        if (num in df.columns) and (den in df.columns):
            rname = f"{num}_per_{den}"
            df[rname] = df[num].astype(float) / (df[den].astype(float) + 1.0)
            xratio_cols.append(rname)


    df["cycle_progress"] = (
        df.groupby(ID_COL).cumcount(ascending=True) /
        df.groupby(ID_COL)[ID_COL].transform("count").clip(lower=1)
    )

    feature_cols = (
        base_feature_cols
        + lagdelta_cols
        + dratio_cols
        + roll_cols
        + xratio_cols
        + ["cycle_progress"]
    )

    df[feature_cols] = df[feature_cols].astype(float)

    return df, feature_cols

def apply_medians(X: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """
    Ensure all columns used at train time exist, same order as medians.index,
    and fill NaNs with medians.
    """
    X2 = X.copy()
    for c in medians.index:
        if c not in X2.columns:
            X2[c] = medians[c]

    X2 = X2[medians.index]
    return X2.fillna(medians)



class InfraRULPredictor:
    """
    Expected attributes (set at training time before pickling):
      - self.rf            : trained RandomForestRegressor
      - self.scaler        : fitted StandardScaler
      - self.medians       : Series of medians (index = feature_cols)
      - self.lower_bounds  : Series of lower winsor bounds
      - self.upper_bounds  : Series of upper winsor bounds
      - self.feature_cols  : list of feature column names
      - self.y_cap         : max remaining days used for clipping

    This class exposes:
      - predict_rows(df_in) → DataFrame with predictions added per input row
    """

    def _prepare_matrices(self, df_in: pd.DataFrame):
        """
        Build feature matrix for per-row predictions, using the *same* pipeline
        as training (compute_features + medians + winsor + scaler).

        We preserve original row order using a _row_id helper column.
        """
        if not hasattr(self, "feature_cols"):
            raise RuntimeError("InfraRULPredictor is missing 'feature_cols' attribute.")

        feature_cols = list(self.feature_cols)

        
        df_work = df_in.copy()
        df_work["_row_id"] = np.arange(len(df_work))

        
        df_feat, _ = compute_features(df_work, for_inference=True)

       
        if "_row_id" in df_feat.columns:
            df_feat = df_feat.sort_values("_row_id").reset_index(drop=True)
        else:
            
            df_feat = df_feat.reset_index(drop=True)

        
        X_feat = df_feat[feature_cols].copy()

        
        X_med = apply_medians(X_feat, self.medians)
        X_w = winsorize_by_bounds(X_med, self.lower_bounds, self.upper_bounds)
        X_rf = self.scaler.transform(X_w.values)

       
        base_df = df_in.reset_index(drop=True).copy()
        return X_rf, base_df

    def predict_rows(self, df_in: pd.DataFrame) -> pd.DataFrame:
        """
        Predict remaining life per row:
          - pred_remaining_cont  : continuous (float)
          - pred_remaining_round : rounded days (int)
        """
        if not hasattr(self, "rf"):
            raise RuntimeError("InfraRULPredictor is missing 'rf' attribute.")

        X_rf, base_df = self._prepare_matrices(df_in)

        preds_cont = np.maximum(self.rf.predict(X_rf), 0.0)
        y_cap = getattr(self, "y_cap", None)
        preds_round = clip_round_days(preds_cont, y_cap=y_cap, as_int=True)

        base_df["pred_remaining_cont"] = preds_cont.astype(float)
        base_df["pred_remaining_round"] = preds_round.astype(int)
        return base_df


def _install_unpickle_shim():
    """
    Register a fake module 'app.models' that exposes InfraRULPredictor,
    so pickles referencing 'app.models.InfraRULPredictor' can be loaded.
    (Safe even if pickles reference 'core.InfraRULPredictor'.)
    """
    if "app" not in sys.modules:
        sys.modules["app"] = types.ModuleType("app")
    if "app.models" not in sys.modules:
        m = types.ModuleType("app.models")
        InfraRULPredictor.__module__ = "app.models"
        m.InfraRULPredictor = InfraRULPredictor
        sys.modules["app.models"] = m
        setattr(sys.modules["app"], "models", m)


_model = None
_is_infra_rul = False


def _debug_env():
    print("[debug] cwd:", os.getcwd(), flush=True)
    try:
        print("[debug] files in cwd:", os.listdir("."), flush=True)
    except Exception:
        pass
    amd = os.getenv("AZUREML_MODEL_DIR")
    print("[debug] AZUREML_MODEL_DIR:", amd, flush=True)
    if amd and os.path.exists(amd):
        for root, dirs, files in os.walk(amd):
            print(f"[debug] model dir listing {root}: {files}", flush=True)


def _find_model_file():
    """
    Try to locate MODEL_FILE_NAME:
      1) next to core.py (cwd)
      2) under AZUREML_MODEL_DIR
      3) recursive search from cwd
    """
    here = os.getcwd()
    local_path = os.path.join(here, MODEL_FILE_NAME)
    if os.path.exists(local_path):
        print("[init] Found model next to core.py:", local_path, flush=True)
        return local_path

    amd = os.getenv("AZUREML_MODEL_DIR")
    if amd:
        mounted_path = os.path.join(amd, MODEL_FILE_NAME)
        if os.path.exists(mounted_path):
            print("[init] Found model under AZUREML_MODEL_DIR:", mounted_path, flush=True)
            return mounted_path

    for root, _, files in os.walk(here):
        if MODEL_FILE_NAME in files:
            p = os.path.join(root, MODEL_FILE_NAME)
            print("[init] Found model by recursive search:", p, flush=True)
            return p

    raise FileNotFoundError(
        f"Could not find {MODEL_FILE_NAME} next to core.py or under AZUREML_MODEL_DIR"
    )


def init():
    """
    Called once when the Azure ML endpoint starts.
    Loads the bundled InfraRULPredictor model from the mounted model directory.
    """
    global _model, _is_infra_rul
    try:
        _debug_env()
        _install_unpickle_shim()
        model_path = _find_model_file()
        _model = joblib.load(model_path)
        _is_infra_rul = hasattr(_model, "predict_rows")
        print("[init] Model loaded OK; is_infra_rul:", _is_infra_rul, flush=True)
    except Exception:
        print("[init] FAILED with exception:\n" + traceback.format_exc(), flush=True)
        raise


def _payload_to_df(payload: dict) -> pd.DataFrame:
    """
    Expect payload of the form:
      {
        "data": [ {col: value, ...}, ... ]   # list of row dicts
      }
    OR:
      {
        "data": [[...], [...], ...],
        "columns": ["col1","col2",...]
      }
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object with a 'data' field.")

    data = payload.get("data", [])
    columns = payload.get("columns", None)

    
    if isinstance(data, list) and data and isinstance(data[0], dict):
        df = pd.DataFrame(data)
    else:
        
        if columns is None:
            raise ValueError("When sending matrix data, include 'columns'.")
        df = pd.DataFrame(data, columns=columns)

    
    if ID_COL not in df.columns:
        df[ID_COL] = "device_1"

    return df


def run(raw_data):
    """
    AzureML entrypoint.

    Example payload:
      {
        "data": [
          {
            "imei": "12345",
            "cum_events": 100,
            "cum_pir_events": 80,
            ...
          },
          ...
        ]
      }

    Returns:
      {
        "predictions": [
          {
            "imei": "...",
            "pred_remaining_cont": ...,
            "pred_remaining_round": ...
          },
          ...
        ],
        "details": {
          "n_rows": <int>
        }
      }
    """
    try:
        payload = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
        df_in = _payload_to_df(payload)

        if _is_infra_rul:
            out_df = _model.predict_rows(df_in)

            preds: List[dict[str, Any]] = []
            for _, row in out_df.iterrows():
                preds.append({
                    "imei": str(row.get(ID_COL, "")),
                    "pred_remaining_cont": float(row["pred_remaining_cont"]),
                    "pred_remaining_round": int(row["pred_remaining_round"]),
                })

            return {
                "predictions": preds,
                "details": {"n_rows": len(preds)}
            }
        else:
            
            df_num = df_in.select_dtypes(include=[np.number])
            preds = np.asarray(_model.predict(df_num.values), dtype=float)
            return {"predictions": preds.tolist()}
    except Exception:
        return {"error": traceback.format_exc()}