from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from config import ID_COL, TARGET_COL
from features import compute_features, winsorize_by_bounds, clip_round_days


@dataclass
class InfraRULModel:
    """
    Full infra RUL snapshot model bundle:
    - RF model
    - scaler
    - medians for filling
    - winsorization bounds
    - feature_cols list
    - y_cap for clipping remaining days
    """
    rf: RandomForestRegressor
    scaler: StandardScaler
    medians: pd.Series
    lower_bounds: pd.Series
    upper_bounds: pd.Series
    feature_cols: List[str]
    y_cap: float

    def predict_df(self, df_in: pd.DataFrame) -> pd.DataFrame:
        """
        Take a raw dataframe (same type of input CSV as today),
        run full pipeline, and return df with prediction columns.
        """
        # Build features with same logic as training / api.py
        df_feat, _ = compute_features(df_in, for_inference=True)

        X = df_feat[self.feature_cols].copy()
        X = X.fillna(self.medians)

        Xw = winsorize_by_bounds(X, self.lower_bounds, self.upper_bounds)
        Xs = self.scaler.transform(Xw.values)

        preds_cont = np.maximum(self.rf.predict(Xs), 0.0)
        preds_round = clip_round_days(preds_cont, self.y_cap, as_int=True)

        out = df_in.copy()
        out["pred_remaining_cont"] = preds_cont
        out["pred_remaining_round"] = preds_round
        return out

    def predict(self, df_in: pd.DataFrame):
        """
        Convenience: just return list of dicts (for APIs).
        """
        out = self.predict_df(df_in)
        return out[["pred_remaining_cont", "pred_remaining_round"]].to_dict(orient="records")
