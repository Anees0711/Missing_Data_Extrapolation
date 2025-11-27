import pandas as pd
import numpy as np
import streamlit as st
from joblib import load

from config import (
    MODEL_PATH, SCALER_PATH, MEDIANS_PATH, BOUNDS_PATH, META_PATH,
    ID_COL, TARGET_COL
)
from features import compute_features, winsorize_by_bounds, clip_round_days

st.set_page_config(page_title="Infra RUL Predictor (RF)", layout="wide")
st.title("Infra Remaining Life Predictor — RandomForest (latest-row input)")

rf = load(MODEL_PATH)
scaler = load(SCALER_PATH)
medians = load(MEDIANS_PATH)
bounds = load(BOUNDS_PATH)
meta = load(META_PATH)

feature_cols = meta["feature_cols"]
y_cap = meta["y_cap"]
lower_bounds = bounds["lower"]
upper_bounds = bounds["upper"]

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded:
    df_in = pd.read_csv(uploaded)
    st.write("Input preview:", df_in.head())

    df_feat, _ = compute_features(df_in, for_inference=True)

    X = df_feat[feature_cols].copy()
    X = X.fillna(medians)
    Xw = winsorize_by_bounds(X, lower_bounds, upper_bounds)
    Xs = scaler.transform(Xw.values)

    preds_cont = np.maximum(rf.predict(Xs), 0.0)
    preds_round = clip_round_days(preds_cont, y_cap, as_int=True)

    df_out = df_in.copy()
    df_out["pred_remaining_cont"] = preds_cont
    df_out["pred_remaining_round"] = preds_round

    st.subheader("Predictions per row")
    st.dataframe(df_out)

    if ID_COL in df_out.columns:
        if "Service_days" in df_out.columns:
            latest_rows = df_out.sort_values([ID_COL, "Service_days"], ascending=[True, True]) \
                                .groupby(ID_COL).tail(1)
        else:
            latest_rows = df_out.groupby(ID_COL).tail(1)

        st.subheader("Latest row per IMEI (as provided)")
        st.dataframe(latest_rows[[ID_COL, "pred_remaining_cont", "pred_remaining_round"]])
