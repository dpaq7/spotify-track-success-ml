# Spotify Track Success Prediction

Reproducible supervised ML workflow to estimate whether a Spotify track is likely to perform strongly based on public track metadata and audio features.

## Recruiter Summary

This project demonstrates an end-to-end junior data science workflow: public dataset ingestion, configurable target definition, feature engineering, baseline comparison, model training, evaluation, error analysis, model-card documentation, generated figures, and CI-backed smoke tests.

## Problem

Music and media teams often want an early read on whether a track has characteristics associated with stronger platform performance. This project frames that as supervised classification: predict whether a Spotify track has a popularity score at or above a configurable threshold.

The target is a proxy outcome, not a business guarantee. The model does not estimate first-month streams, revenue, playlist placement, or artist career impact.

## Technical Stack

- Python
- pandas and NumPy
- scikit-learn
- matplotlib and seaborn
- PyYAML configuration
- pytest
- GitHub Actions

## Results

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Baseline | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Best model: Random forest | 0.8754 | 0.6565 | 0.6096 | 0.7113 |

Metrics were generated on 2026-04-30 with the first 15,000 rows of the public dataset and `successful = popularity >= 50`.

## Problem

Music teams often need an early read on whether a track has the observable characteristics of stronger-performing songs. This project uses metadata and audio features to explore that question.

## Data

The default dataset is the public Hugging Face mirror of `maharshipandya/spotify-tracks-dataset`, a CSV with Spotify track metadata, popularity, and audio features.

- Source: https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
- Default file URL: `https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv`
- Target: `successful = popularity >= 50`

The target threshold is configurable in `configs/train.yaml`. It is a proxy outcome, not a direct measure of first-month streams, revenue, or artist career impact.

## Methods

- Baseline: majority-class `DummyClassifier`
- Candidate models: logistic regression and random forest
- Features: track audio features, duration, explicit flag, mode/key/time signature, and genre
- Evaluation: ROC-AUC, F1, precision, recall, confusion matrix, ROC curve, and false positive/false negative error samples

## Reproducible Quickstart

```bash
make setup
make train
make evaluate
```

The first training run downloads the public CSV into `data/raw/spotify_tracks.csv`. The config samples the first 15,000 rows by default so the project remains recruiter-runnable on a laptop.

## Screenshots and Report Links

The repository includes generated model reports and figures:

- [Model report](reports/model_report.md)
- [Model card](model_card.md)
- [Metrics JSON](reports/metrics.json)
- [Confusion matrix](reports/figures/confusion_matrix.png)
- [ROC curve](reports/figures/roc_curve.png)
- [Target balance](reports/figures/target_balance.png)
- [Error probability distribution](reports/figures/error_probability_distribution.png)
- [Resume alignment](docs/resume_alignment.md)

## Repository Structure

```text
configs/train.yaml              Training and data configuration
src/spotify_success/            Reusable package code
tests/                          Pytest smoke and feature tests
reports/model_report.md         Generated model report
reports/figures/                Generated evaluation figures
model_card.md                   Intended use, limitations, and risk notes
```

## Limitations

- Spotify popularity is a platform-specific, time-dependent proxy.
- Audio features alone do not capture marketing budget, artist reach, playlist placement, release timing, or social media activity.
- The public dataset is a historical snapshot and may not represent current Spotify catalog dynamics.
- This is a portfolio project, not a production A&R decision system.
