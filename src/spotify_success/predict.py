from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from spotify_success.features import select_feature_frame


def predict_success_probability(model_path: str | Path, tracks: pd.DataFrame) -> pd.Series:
    model = joblib.load(model_path)
    probabilities = model.predict_proba(select_feature_frame(tracks))[:, 1]
    return pd.Series(probabilities, index=tracks.index, name="success_probability")
