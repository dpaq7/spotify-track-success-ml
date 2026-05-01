# Resume Alignment: Spotify Track Success ML

## Target Roles

- Junior data scientist
- Machine learning analyst
- Media analytics analyst
- Applied ML portfolio reviewer screen

## Skills Demonstrated

- Public dataset ingestion and configurable sampling
- Target engineering with an explicit proxy outcome
- Feature engineering for tabular ML
- Baseline, logistic regression, and random forest comparison
- ROC-AUC, F1, precision, recall, confusion matrix, and ROC curve reporting
- Error analysis with false-positive and false-negative samples
- Model card and limitation documentation
- CI-backed smoke tests

## Evidence-Based Resume Bullets

- Built a reproducible supervised ML workflow on 15,000 rows from a public Spotify tracks dataset, using `successful = popularity >= 50` as a configurable proxy target.
- Compared majority baseline, logistic regression, and random forest models; the committed run selected random forest with ROC-AUC 0.8754, F1 0.6565, precision 0.6096, and recall 0.7113.
- Generated a model report, model card, confusion matrix, ROC curve, target-balance chart, and error samples documenting false positives, false negatives, and business limitations.

## Interview Talking Points

- Why Spotify popularity is a proxy label and not a causal measure of track success.
- How the threshold choice affects class balance and business interpretation.
- Why baseline comparison matters when the target rate is 0.243.
- How false positives and false negatives differ for a music analytics use case.
- What features are missing for real prediction: marketing spend, playlist placement, artist audience, release timing, and social signals.

