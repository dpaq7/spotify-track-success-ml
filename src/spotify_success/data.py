from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_DATA_URL = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/"
    "resolve/main/dataset.csv"
)


def ensure_dataset(raw_path: str | Path, url: str = DEFAULT_DATA_URL) -> Path:
    """Download the public dataset if it is not already present."""
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        df = pd.read_csv(url)
        df.to_csv(path, index=False)
    return path


def load_tracks(raw_path: str | Path, url: str = DEFAULT_DATA_URL, max_rows: int | None = None) -> pd.DataFrame:
    """Load Spotify tracks from disk, downloading the public CSV when needed."""
    path = ensure_dataset(raw_path, url)
    return pd.read_csv(path, nrows=max_rows)


def clean_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Keep valid rows and normalize column types used by the model."""
    cleaned = df.copy()
    if "Unnamed: 0" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Unnamed: 0"])
    cleaned = cleaned.dropna(subset=["popularity", "track_name"])
    cleaned = cleaned[(cleaned["popularity"] >= 0) & (cleaned["popularity"] <= 100)]
    if "explicit" in cleaned.columns:
        cleaned["explicit"] = cleaned["explicit"].astype(str).str.lower().isin(["true", "1", "yes"])
    return cleaned.reset_index(drop=True)


def add_target(df: pd.DataFrame, threshold: int = 50) -> pd.DataFrame:
    """Add the binary success target based on Spotify popularity."""
    labeled = df.copy()
    labeled["successful"] = (labeled["popularity"] >= threshold).astype(int)
    return labeled
