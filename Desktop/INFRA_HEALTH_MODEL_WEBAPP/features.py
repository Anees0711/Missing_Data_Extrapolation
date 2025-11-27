import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any

from config import (
    ID_COL, TARGET_COL, ROLL_WINDOW, REQUIRED_FEATURES
)

np.seterr(all="ignore")

def winsorize_by_bounds(X: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> pd.DataFrame:
    Xw = X.copy()
    for c in Xw.columns:
        lb = float(lo[c]); ub = float(hi[c])
        if lb > ub: lb, ub = ub, lb
        Xw[c] = Xw[c].clip(lower=lb, upper=ub)
    return Xw

def clip_round_days(arr, y_cap=None, as_int=True):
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
    Returns:
      df (with all engineered columns)
      feature_cols (ordered list used for model)
    If for_inference=True:
      - skips strict requirement for Predicted_Days/Service_days
      - creates placeholder TARGET_COL/Predicted_Days if missing
      (does NOT affect feature logic because these are excluded anyway)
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

