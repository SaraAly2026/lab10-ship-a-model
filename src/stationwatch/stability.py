from pathlib import Path

import pandas as pd

from stationwatch.config import Config
from stationwatch.train import run_experiment


def run_stability():
    seeds = [42, 70, 100]
    rows = []

    for seed in seeds:
        config = Config(
            seed=seed,
            model_type="logistic",
            logistic_c=10,
            threshold=0.15,
        )

        run = run_experiment(config)

        row = {
            "seed": seed,
            **run["validation_metrics"],
            "data_fingerprint": run["data_fingerprint"],
            "git_commit": run["git_commit"],
        }

        rows.append(row)

    df = pd.DataFrame(rows)

    Path("reports").mkdir(exist_ok=True)

    df.to_csv("reports/stability.csv", index=False)

    return df


if __name__ == "__main__":
    df = run_stability()

    print(df.to_string(index=False))

    print("\nF2 Stability Summary")
    print("Mean:", df["f2"].mean())
    print("Minimum:", df["f2"].min())
    print("Maximum:", df["f2"].max())
    print("Range:", df["f2"].max() - df["f2"].min())
