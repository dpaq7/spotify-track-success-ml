from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from spotify_success.data import add_target, clean_tracks, load_tracks
from spotify_success.features import build_preprocessor, select_feature_frame


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _score_model(model: Pipeline | DummyClassifier, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else predictions
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def _plot_target_balance(df: pd.DataFrame, figures_dir: Path) -> None:
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="successful")
    plt.title("Target balance")
    plt.xlabel("Successful track")
    plt.ylabel("Track count")
    plt.tight_layout()
    plt.savefig(figures_dir / "target_balance.png", dpi=160)
    plt.close()


def _plot_confusion_matrix(best_model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, figures_dir: Path) -> None:
    ConfusionMatrixDisplay.from_estimator(best_model, x_test, y_test, cmap="Blues")
    plt.title("Best model confusion matrix")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=160)
    plt.close()


def _plot_roc(best_model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, figures_dir: Path) -> None:
    RocCurveDisplay.from_estimator(best_model, x_test, y_test)
    plt.title("Best model ROC curve")
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curve.png", dpi=160)
    plt.close()


def _plot_error_distribution(df_errors: pd.DataFrame, figures_dir: Path) -> None:
    if df_errors.empty:
        return
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df_errors, x="probability_success", hue="error_type", bins=20)
    plt.title("False positive/false negative probability distribution")
    plt.xlabel("Predicted probability of success")
    plt.tight_layout()
    plt.savefig(figures_dir / "error_probability_distribution.png", dpi=160)
    plt.close()


def _write_report(report_path: Path, metrics: dict, errors: pd.DataFrame, best_model_name: str) -> None:
    rows = []
    for name, result in metrics["models"].items():
        rows.append(
            f"| {name} | {result['roc_auc']:.4f} | {result['f1']:.4f} | "
            f"{result['precision']:.4f} | {result['recall']:.4f} |"
        )
    if not errors.empty:
        columns = [
            "track_name",
            "artists",
            "track_genre",
            "popularity",
            "successful",
            "prediction",
            "probability_success",
            "error_type",
        ]
        error_preview = errors.head(10)[columns].to_markdown(index=False)
    else:
        error_preview = "No false positives or false negatives in this run."
    report_path.write_text(
        "\n".join(
            [
                "# Model Report",
                "",
                f"Best model: `{best_model_name}`",
                "",
                "## Metrics",
                "",
                "| Model | ROC-AUC | F1 | Precision | Recall |",
                "|---|---:|---:|---:|---:|",
                *rows,
                "",
                "## Error Analysis",
                "",
                "False positives are tracks predicted as successful with popularity below the target threshold. "
                "False negatives are tracks predicted as not successful despite meeting the threshold.",
                "",
                error_preview,
                "",
                "## Generated Figures",
                "",
                "- `reports/figures/target_balance.png`",
                "- `reports/figures/confusion_matrix.png`",
                "- `reports/figures/roc_curve.png`",
                "- `reports/figures/error_probability_distribution.png`",
                "",
                "## Limitations",
                "",
                "- Popularity is a proxy, not a causal measure of streaming success.",
                "- The model does not include artist reach, playlisting, paid promotion, seasonality, or release strategy.",
                "- Results are tied to the public dataset snapshot used during this run.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def run_experiment(config: dict) -> dict:
    data_cfg = config["data"]
    output_cfg = config["outputs"]
    figures_dir = Path(output_cfg["figures_dir"])
    model_dir = Path(output_cfg["model_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_tracks(data_cfg["raw_path"], data_cfg["url"], data_cfg.get("max_rows"))
    df = add_target(clean_tracks(df), data_cfg.get("target_threshold", 50))
    x = select_feature_frame(df)
    y = df["successful"]

    x_train, x_test, y_train, y_test, _, idx_test = train_test_split(
        x,
        y,
        df.index,
        test_size=config["split"].get("test_size", 0.25),
        random_state=config["split"].get("random_state", 42),
        stratify=y,
    )

    random_state = config["models"].get("random_state", 42)
    models = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "Random forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=config["models"].get("random_forest_estimators", 150),
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    metrics = {"data": {"rows": int(len(df)), "target_rate": round(float(y.mean()), 4)}, "models": {}}
    fitted_models = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted_models[name] = model
        metrics["models"][name] = _score_model(model, x_test, y_test)

    best_model_name = max(metrics["models"], key=lambda name: metrics["models"][name]["roc_auc"])
    best_model = fitted_models[best_model_name]
    probabilities = best_model.predict_proba(x_test)[:, 1]
    predictions = best_model.predict(x_test)
    error_rows = df.loc[idx_test].copy()
    error_rows["prediction"] = predictions
    error_rows["probability_success"] = probabilities.round(4)
    error_rows = error_rows[error_rows["successful"] != error_rows["prediction"]].copy()
    error_rows["error_type"] = error_rows.apply(
        lambda row: "false_positive" if row["prediction"] == 1 else "false_negative",
        axis=1,
    )

    _plot_target_balance(df, figures_dir)
    _plot_confusion_matrix(best_model, x_test, y_test, figures_dir)
    _plot_roc(best_model, x_test, y_test, figures_dir)
    _plot_error_distribution(error_rows, figures_dir)

    metrics["best_model"] = best_model_name
    Path(output_cfg["metrics_path"]).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(best_model, model_dir / "best_model.joblib")
    error_rows.to_csv(Path("reports") / "error_samples.csv", index=False)
    _write_report(Path(output_cfg["report_path"]), metrics, error_rows, best_model_name)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()
    metrics = run_experiment(load_config(args.config))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
