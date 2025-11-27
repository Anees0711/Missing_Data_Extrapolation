import joblib
import numpy as np
import pandas as pd
from joblib import dump
from core import InfraRULPredictor
from config import ARTIFACT_DIR
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    CSV_PATH, ID_COL, TARGET_COL, RANDOM_STATE, TEST_SIZE,
    MODEL_PATH, SCALER_PATH, MEDIANS_PATH, BOUNDS_PATH, META_PATH,
    BUNDLE_MODEL_PATH,
)
from features import compute_features, winsorize_by_bounds, clip_round_days
from model_bundle import InfraRULModel


np.seterr(all="ignore")

def main():
    df = pd.read_csv(CSV_PATH)
    print("Loaded data shape:", df.shape)

    df, feature_cols = compute_features(df, for_inference=False)

    groups_all = df[ID_COL].astype(str).values
    y_all = df[TARGET_COL].astype(float).values
    X_all = df[feature_cols].copy()

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X_all, y_all, groups_all))

    X_train, X_test = X_all.iloc[train_idx].copy(), X_all.iloc[test_idx].copy()
    y_train, y_test = y_all[train_idx].copy(), y_all[test_idx].copy()

    print(f"Train devices: {len(set(groups_all[train_idx]))} | Test devices: {len(set(groups_all[test_idx]))}")
    print(f"Train rows: {len(train_idx)} | Test rows: {len(test_idx)}")


    medians = X_train.median(axis=0)
    X_train = X_train.fillna(medians)
    X_test  = X_test.fillna(medians)

    q1 = X_train.quantile(0.25, axis=0)
    q3 = X_train.quantile(0.75, axis=0)
    iqr = (q3 - q1).replace(0.0, np.nan)
    lower_bounds = (q1 - 1.5 * iqr)
    upper_bounds = (q3 + 1.5 * iqr)

    for c in feature_cols:
        if not np.isfinite(lower_bounds[c]):
            lower_bounds[c] = float(np.nanmin(X_train[c].values)) if np.isfinite(np.nanmin(X_train[c].values)) else 0.0
        if not np.isfinite(upper_bounds[c]):
            upper_bounds[c] = float(np.nanmax(X_train[c].values)) if np.isfinite(np.nanmax(X_train[c].values)) else 0.0

    X_train_w = winsorize_by_bounds(X_train, lower_bounds, upper_bounds)
    X_test_w  = winsorize_by_bounds(X_test,  lower_bounds, upper_bounds)

    scaler = StandardScaler()
    scaler.fit(X_train_w.values)
    X_train_s = scaler.transform(X_train_w.values)
    X_test_s  = scaler.transform(X_test_w.values)


    train_df = df.iloc[train_idx]
    device_counts = train_df.groupby(ID_COL).size()
    w_train = train_df[ID_COL].map(lambda x: 1.0 / device_counts[x]).values


    rf = RandomForestRegressor(
        n_estimators=800,
        max_depth=10,
        min_samples_leaf=4,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf.fit(X_train_s, y_train, sample_weight=w_train)
    print("RandomForest OOB R² (train):", rf.oob_score_)


    y_cap = float(np.max(y_train)) if y_train.size else 0.0
    preds_cont = np.maximum(rf.predict(X_test_s), 0.0)
    preds_rem = clip_round_days(preds_cont, y_cap, as_int=True)

    mae = mean_absolute_error(y_test, preds_cont)
    rmse = np.sqrt(mean_squared_error(y_test, preds_cont))
    r2 = r2_score(y_test, preds_cont)

    print("\n=== Evaluation (Remaining Days) ===")
    print("MAE : %.3f" % mae)
    print("RMSE: %.3f" % rmse)
    print("R²  : %.3f" % r2)
    print("\n===== RandomForest Summary (Test) =====")
    print("RandomForest → MAE: %.3f, RMSE: %.3f, R²: %.3f" % (mae, rmse, r2))

    df_test = df.iloc[test_idx].copy()
    df_test["pred_remaining_cont"] = preds_cont
    df_test["pred_remaining_round"] = preds_rem

    latest_idx = df_test.groupby(ID_COL)[TARGET_COL].idxmin()

    latest_rows = (
        df_test.loc[latest_idx, [ID_COL, TARGET_COL, "pred_remaining_cont", "pred_remaining_round"]]
          .rename(columns={
              TARGET_COL: "actual_remaining_days",
              "pred_remaining_cont": "predicted_remaining_days_cont",
              "pred_remaining_round": "predicted_remaining_days_round"
          })
          .sort_values(ID_COL)
          .reset_index(drop=True)
    )

    print("\n=== Test IMEIs: Actual vs Predicted (Latest Row per IMEI) ===")
    print(latest_rows.to_string(index=False))


    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n=== Top 25 Feature Importances ===")
    print(imp.head(25).to_string())

    for f in ["conn_success_ratio", "burden_stage_interaction"]:
        if f in imp.index:
            print(f"\nImportance[{f}] = {imp[f]:.6f}")

    dump(rf, MODEL_PATH)
    dump(scaler, SCALER_PATH)
    dump(medians, MEDIANS_PATH)
    dump({"lower": lower_bounds, "upper": upper_bounds}, BOUNDS_PATH)
    dump({"feature_cols": feature_cols, "y_cap": y_cap}, META_PATH)

    bundle = InfraRULPredictor()
    bundle.rf = rf
    bundle.scaler = scaler
    bundle.medians = medians
    bundle.lower_bounds = lower_bounds
    bundle.upper_bounds = upper_bounds
    bundle.feature_cols = feature_cols
    bundle.y_cap = y_cap

    bundle_path = ARTIFACT_DIR / "infra_rul_model.pkl"
    joblib.dump(bundle, bundle_path)
    print("Bundled InfraRUL model saved to:", bundle_path)

    print(f"\nArtifacts saved to: {MODEL_PATH.parent.resolve()}")
    print(f"Bundled AzureML model: {BUNDLE_MODEL_PATH.resolve()}")

if __name__ == "__main__":
    main()
