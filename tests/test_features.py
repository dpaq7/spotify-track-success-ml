import pandas as pd

from spotify_success.data import add_target, clean_tracks
from spotify_success.features import build_preprocessor, select_feature_frame


def test_target_definition_uses_configured_threshold():
    df = pd.DataFrame({"track_name": ["a", "b"], "popularity": [49, 50]})
    labeled = add_target(clean_tracks(df), threshold=50)
    assert labeled["successful"].tolist() == [0, 1]


def test_preprocessor_transforms_expected_columns():
    df = pd.DataFrame(
        {
            "duration_ms": [200000, 180000],
            "danceability": [0.5, 0.8],
            "energy": [0.6, 0.7],
            "key": [1, 2],
            "loudness": [-6.0, -8.0],
            "mode": [1, 0],
            "speechiness": [0.04, 0.08],
            "acousticness": [0.2, 0.1],
            "instrumentalness": [0.0, 0.01],
            "liveness": [0.1, 0.2],
            "valence": [0.4, 0.9],
            "tempo": [120.0, 130.0],
            "time_signature": [4, 4],
            "explicit": [False, True],
            "track_genre": ["rock", "pop"],
        }
    )
    transformed = build_preprocessor().fit_transform(select_feature_frame(df))
    assert transformed.shape[0] == 2
