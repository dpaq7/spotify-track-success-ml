# Model Report

Best model: `Random forest`

## Metrics

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Baseline | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | 0.8222 | 0.5765 | 0.4340 | 0.8584 |
| Random forest | 0.8754 | 0.6565 | 0.6096 | 0.7113 |

## Error Analysis

False positives are tracks predicted as successful with popularity below the target threshold. False negatives are tracks predicted as not successful despite meeting the threshold.

| track_name                                     | artists           | track_genre   |   popularity |   successful |   prediction |   probability_success | error_type     |
|:-----------------------------------------------|:------------------|:--------------|-------------:|-------------:|-------------:|----------------------:|:---------------|
| 紅豆                                           | Faye Wong         | cantopop      |           55 |            1 |            0 |                0.1634 | false_negative |
| You Do You                                     | Zayde Wølf        | blues         |           53 |            1 |            0 |                0.3266 | false_negative |
| St. James Infirmary Blues                      | The White Stripes | blues         |           50 |            1 |            0 |                0.4384 | false_negative |
| Secret Night~It's My Treat~ [WANDS 第5期 ver.] | WANDS             | anime         |           35 |            0 |            1 |                0.6424 | false_positive |
| メレンゲ                                       | Macaroni Empitsu  | anime         |           37 |            0 |            1 |                0.782  | false_positive |
| Give Me Your Forever                           | Zack Tabudlo      | acoustic      |           32 |            0 |            1 |                0.8238 | false_positive |
| Wicked Ones                                    | Dorothy           | blues         |            0 |            0 |            1 |                0.5943 | false_positive |
| Love Nwantiti                                  | Andrew Foy        | acoustic      |           30 |            0 |            1 |                0.508  | false_positive |
| We're Going to Be Friends                      | The White Stripes | blues         |           67 |            1 |            0 |                0.4125 | false_negative |
| In Bloom                                       | Sturgill Simpson  | alternative   |            0 |            0 |            1 |                0.5896 | false_positive |

## Generated Figures

- `reports/figures/target_balance.png`
- `reports/figures/confusion_matrix.png`
- `reports/figures/roc_curve.png`
- `reports/figures/error_probability_distribution.png`

## Limitations

- Popularity is a proxy, not a causal measure of streaming success.
- The model does not include artist reach, playlisting, paid promotion, seasonality, or release strategy.
- Results are tied to the public dataset snapshot used during this run.
