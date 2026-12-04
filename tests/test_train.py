from stationwatch.config import Config
from stationwatch.train import train_baseline, train_model


def test_training_reproducibility():
    config = Config(logistic_c=10, threshold=0.15)

    _, metrics1, fingerprint1 = train_model(config)
    _, metrics2, fingerprint2 = train_model(config)

    assert metrics1 == metrics2
    assert fingerprint1 == fingerprint2


def test_model_beats_baseline():
    config = Config(logistic_c=10, threshold=0.15)

    _, baseline_metrics, _ = train_baseline(config)
    _, model_metrics, _ = train_model(config)

    assert model_metrics["f2"] > baseline_metrics["f2"]
