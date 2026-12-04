import json
from dataclasses import asdict
from pathlib import Path

from sklearn.metrics import confusion_matrix

from bike_data import TARGET
from stationwatch.config import load_config
from stationwatch.data import split_data
from stationwatch.tracking import get_git_commit
from stationwatch.train import calculate_metrics, train_model


def evaluate_final(config):
    output_path = Path("reports/final.json")

    if output_path.exists():
        raise ValueError("Final test evaluation already exists")

    model, validation_metrics, fingerprint = train_model(config)

    _, _, test = split_data(config)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    probabilities = model.predict_proba(X_test)[:, 1]
    y_pred = (probabilities >= config.threshold).astype(int)

    test_metrics = calculate_metrics(y_test, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    results = {
        "config": asdict(config),
        "data_fingerprint": fingerprint,
        "git_commit": get_git_commit(),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_rows": len(test),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    return results


if __name__ == "__main__":
    config = load_config("configs/final.yaml")
    results = evaluate_final(config)

    print(json.dumps(results, indent=4))
