from pathlib import Path

import pandas as pd

from spotify_success.train import run_experiment


def test_smoke_training_writes_metrics(tmp_path: Path):
    rows = []
    for idx in range(80):
        rows.append(
            {
                "track_name": f"track-{idx}",
                "artists": "artist",
                "popularity": 65 if idx % 2 else 35,
                "duration_ms": 180000 + idx,
                "danceability": 0.7 if idx % 2 else 0.3,
                "energy": 0.75 if idx % 2 else 0.35,
                "key": idx % 12,
                "loudness": -5.0 if idx % 2 else -12.0,
                "mode": idx % 2,
                "speechiness": 0.05,
                "acousticness": 0.2,
                "instrumentalness": 0.0,
                "liveness": 0.1,
                "valence": 0.8 if idx % 2 else 0.2,
                "tempo": 120.0,
                "time_signature": 4,
                "explicit": False,
                "track_genre": "test",
            }
        )
    raw_path = tmp_path / "tracks.csv"
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    config = {
        "data": {
            "url": "",
            "raw_path": str(raw_path),
            "max_rows": None,
            "target_threshold": 50,
        },
        "split": {"test_size": 0.25, "random_state": 42},
        "models": {"random_state": 42, "random_forest_estimators": 10},
        "outputs": {
            "metrics_path": str(tmp_path / "metrics.json"),
            "model_dir": str(tmp_path / "models"),
            "figures_dir": str(tmp_path / "figures"),
            "report_path": str(tmp_path / "model_report.md"),
        },
    }
    metrics = run_experiment(config)
    assert "best_model" in metrics
    assert (tmp_path / "metrics.json").exists()
