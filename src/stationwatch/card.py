from pathlib import Path


def metrics_table(metrics):
    lines = [
        "| Metric | Value |",
        "|---|---:|",
    ]

    for name, value in metrics.items():
        lines.append(f"| {name} | {value:.4f} |")

    return "\n".join(lines)


def generate_model_card(metadata):
    config = metadata["config"]

    lines = [
        f"# StationWatch - {metadata['version']}",
        "",
        "## Intended use",
        "",
        "Predict whether a bike station will run out of bikes within the next hour.",
        "Support station restocking decisions.",
        "",
        "## Model",
        "",
        f"- Model type: {config['model_type']}",
        f"- Threshold: {config['threshold']}",
        f"- Random seed: {config['seed']}",
        "",
        "## Data",
        "",
        "- Synthetic dataset: 6,000 station-hour records.",
        "- Training: 60%, validation: 20%, test: 20%.",
        f"- Training fingerprint: {metadata['data_fingerprint']}",
        "",
        "## Results",
        "",
        "### Baseline validation metrics",
        "",
        metrics_table(metadata["baseline_metrics"]),
        "",
        "### Model validation metrics",
        "",
        metrics_table(metadata["validation_metrics"]),
        "",
    ]

    if "test_metrics" in metadata:
        confusion = metadata["confusion_matrix"]

        lines.extend(
            [
                "### Final test metrics",
                "",
                metrics_table(metadata["test_metrics"]),
                "",
                "The held-out test set was evaluated once.",
                "",
                f"- Missed empty stations: {confusion['false_negatives']}",
                f"- False alarms: {confusion['false_positives']}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "This candidate was not evaluated on the test set.",
                "",
            ]
        )

    lines.extend(
        [
            "## Limits",
            "",
            "- Trained on synthetic data, not real station records.",
            "- Performance on real stations has not been verified.",
            "- False alarms may increase unnecessary restocking.",
            "- Missed predictions may leave customers without bikes.",
            "- Predictions should support, not replace, human decisions.",
        ]
    )

    return "\n".join(lines) + "\n"


def write_model_card(version_dir, metadata):
    card_path = Path(version_dir) / "MODEL_CARD.md"

    card_path.write_text(
        generate_model_card(metadata),
        encoding="utf-8",
    )

    return card_path
