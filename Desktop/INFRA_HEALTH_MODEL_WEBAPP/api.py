import io
import pandas as pd
import numpy as np
from joblib import load
from fastapi import FastAPI, UploadFile, File

from config import (
    MODEL_PATH, SCALER_PATH, MEDIANS_PATH, BOUNDS_PATH, META_PATH
)
from features import compute_features, winsorize_by_bounds, clip_round_days

app = FastAPI(title="Infra RUL Snapshot Predictor (RF)")

rf = load(MODEL_PATH)
scaler = load(SCALER_PATH)
medians = load(MEDIANS_PATH)
bounds = load(BOUNDS_PATH)
meta = load(META_PATH)

feature_cols = meta["feature_cols"]
y_cap = meta["y_cap"]
lower_bounds = bounds["lower"]
upper_bounds = bounds["upper"]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content = await file.read()
    df_in = pd.read_csv(io.BytesIO(content))

    # Build features with same pipeline
    df_feat, _ = compute_features(df_in, for_inference=True)

    X = df_feat[feature_cols].copy()
    X = X.fillna(medians)

    Xw = winsorize_by_bounds(X, lower_bounds, upper_bounds)
    Xs = scaler.transform(Xw.values)

    preds_cont = np.maximum(rf.predict(Xs), 0.0)
    preds_round = clip_round_days(preds_cont, y_cap, as_int=True)

    out = df_in.copy()
    out["pred_remaining_cont"] = preds_cont
    out["pred_remaining_round"] = preds_round

    return {
        "n_rows": len(out),
        "predictions": out[["pred_remaining_cont", "pred_remaining_round"]].to_dict(orient="records")
    }