from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_metrics(path: str | Path) -> dict:
    metrics_path = Path(path)
    if not metrics_path.exists():
        raise FileNotFoundError("Run `make train` before `make evaluate`; metrics file is missing.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="reports/metrics.json")
    args = parser.parse_args()
    metrics = load_metrics(args.metrics)
    best_model = metrics["best_model"]
    result = metrics["models"][best_model]
    print(f"Best model: {best_model}")
    print(
        "ROC-AUC={roc_auc:.4f} F1={f1:.4f} Precision={precision:.4f} Recall={recall:.4f}".format(
            **result
        )
    )


if __name__ == "__main__":
    main()
