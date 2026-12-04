from stationwatch.registry import save_model


def test_model_card_generation(tmp_path):
    metadata = {
        "config": {
            "model_type": "logistic",
            "threshold": 0.15,
            "seed": 42,
        },
        "data_fingerprint": "test_fingerprint",
        "baseline_metrics": {
            "accuracy": 0.7483,
            "recall": 0.0,
            "f2": 0.0,
        },
        "validation_metrics": {
            "accuracy": 0.7567,
            "recall": 0.9007,
            "f2": 0.7807,
        },
    }

    model = {"name": "test_model"}

    version_dir = save_model(model, metadata, tmp_path)

    card_path = version_dir / "MODEL_CARD.md"

    assert card_path.exists()

    content = card_path.read_text(encoding="utf-8")

    assert "## Intended use" in content
    assert "## Model" in content
    assert "## Data" in content
    assert "## Results" in content
    assert "## Limits" in content

    assert "Baseline validation metrics" in content
    assert "0.7483" in content
    assert "0.7807" in content

    assert "not evaluated on the test set" in content
