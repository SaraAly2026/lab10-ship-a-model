from pathlib import Path

import pandas as pd

from stationwatch.config import Config
from stationwatch.train import run_baseline, run_experiment


def run_sweep():
    configurations = [
        Config(
            model_type="logistic",
            logistic_c=1,
            threshold=0.5,
        ),
        Config(
            model_type="logistic",
            logistic_c=1,
            threshold=0.15,
        ),
        Config(
            model_type="logistic",
            logistic_c=10,
            threshold=0.15,
        ),
        Config(
            model_type="forest",
            forest_max_depth=10,
            forest_n_estimators=100,
            threshold=0.5,
        ),
        Config(
            model_type="forest",
            forest_max_depth=10,
            forest_n_estimators=100,
            threshold=0.10,
        ),
        Config(
            model_type="forest",
            forest_max_depth=10,
            forest_n_estimators=200,
            threshold=0.10,
        ),
    ]

    results = [run_baseline(Config())]

    for config in configurations:
        run = run_experiment(config)
        results.append(run)

    return results


def export_results(results):
    rows = []

    for run in results:
        row = {
            **run["config"],
            **run["validation_metrics"],
            "data_fingerprint": run["data_fingerprint"],
            "git_commit": run["git_commit"],
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(reports_dir / "results.csv", index=False)

    return df


if __name__ == "__main__":
    results = run_sweep()
    df = export_results(results)

    print(
        df[
            [
                "model_type",
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "f2",
            ]
        ].to_string(index=False)
    )
