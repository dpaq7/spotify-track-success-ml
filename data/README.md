# Data

This project does not commit the raw Spotify dataset.

Run:

```bash
make train
```

The training script downloads the public CSV from:

https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset

Default local path:

```text
data/raw/spotify_tracks.csv
```

The project defines `successful = popularity >= 50` by default. This threshold follows the dataset convention that a popularity score around 50 is a practical high-performance cutoff, but it remains a proxy target.
