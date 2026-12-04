import json
from dataclasses import asdict
from pathlib import Path

from stationwatch.config import load_config
from stationwatch.registry import save_model
from stationwatch.tracking import get_git_commit
from stationwatch.train import train_baseline, train_model


def register_candidate():
    config = load_config(
        "configs/final.yaml",
        overrides={"logistic_c": 1.0},
    )

    model, metrics, fingerprint = train_model(config)

    _, baseline_metrics, _ = train_baseline(config)

    metadata = {
        "config": asdict(config),
        "validation_metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "data_fingerprint": fingerprint,
        "git_commit": get_git_commit(),
    }

    version_dir = save_model(
        model,
        metadata,
        config.registry_dir,
    )

    return version_dir


def register_final():
    config = load_config("configs/final.yaml")

    with Path("reports/final.json").open(encoding="utf-8") as file:
        final_results = json.load(file)

    model, metrics, fingerprint = train_model(config)

    if asdict(config) != final_results["config"]:
        raise ValueError("Configuration mismatch")

    if fingerprint != final_results["data_fingerprint"]:
        raise ValueError("Data fingerprint mismatch")

    if metrics != final_results["validation_metrics"]:
        raise ValueError("Validation metrics mismatch")

    _, baseline_metrics, _ = train_baseline(config)

    metadata = {
        **final_results,
        "baseline_metrics": baseline_metrics,
        "registration_git_commit": get_git_commit(),
    }

    return save_model(
        model,
        metadata,
        config.registry_dir,
    )


if __name__ == "__main__":
    print(register_final())
