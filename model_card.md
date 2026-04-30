# Model Card

## Model Details

- Project: Spotify Track Success Prediction
- Model type: supervised binary classifier
- Base models evaluated: majority baseline, logistic regression, random forest
- Intended input: public Spotify track metadata and audio features
- Target: `successful = popularity >= 50` by default

## Intended Use

This model is intended as a portfolio demonstration of supervised ML workflow design, feature engineering, evaluation, and error analysis. It can help reason about how audio/track features correlate with popularity in a public dataset snapshot.

## Not Intended For

- Production A&R decisions
- Estimating future streaming revenue
- Ranking artists or making contractual decisions
- Causal claims about why a track succeeds

## Data

The default dataset is the public Hugging Face mirror of `maharshipandya/spotify-tracks-dataset`.

## Metrics

Evaluation run: 2026-04-30

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Baseline | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | 0.8222 | 0.5765 | 0.4340 | 0.8584 |
| Random forest | 0.8754 | 0.6565 | 0.6096 | 0.7113 |

The random forest was selected by ROC-AUC in this run.

## Limitations and Risks

- Spotify popularity is a noisy proxy and can change over time.
- The model excludes important business drivers such as marketing spend, playlist placement, artist audience size, release date, and social signals.
- Dataset collection details and representativeness are limited by the public dataset documentation.
- Predictions should be interpreted as exploratory analytics, not business decisions.
