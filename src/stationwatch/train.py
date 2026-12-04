from dataclasses import asdict

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bike_data import TARGET
from stationwatch.config import Config
from stationwatch.data import data_fingerprint, split_data
from stationwatch.tracking import get_git_commit, log_run


def build_model(config: Config):
    if config.model_type == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=config.logistic_c,
                random_state=config.seed,
                max_iter=1000,
            ),
        )

    if config.model_type == "forest":
        return RandomForestClassifier(
            n_estimators=config.forest_n_estimators,
            max_depth=config.forest_max_depth,
            random_state=config.seed,
        )

    raise ValueError("Unsupported model type")


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
    }


def train_model(config: Config):
    train, validation, _ = split_data(config)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    X_val = validation.drop(columns=[TARGET])
    y_val = validation[TARGET]

    model = build_model(config)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    y_pred = (probabilities >= config.threshold).astype(int)

    metrics = calculate_metrics(y_val, y_pred)
    fingerprint = data_fingerprint(train)

    return model, metrics, fingerprint


def train_baseline(config: Config):
    train, validation, _ = split_data(config)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    X_val = validation.drop(columns=[TARGET])
    y_val = validation[TARGET]

    model = DummyClassifier(strategy="most_frequent")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    metrics = calculate_metrics(y_val, y_pred)
    fingerprint = data_fingerprint(train)

    return model, metrics, fingerprint


def run_experiment(config: Config):
    _, metrics, fingerprint = train_model(config)

    run = {
        "config": asdict(config),
        "data_fingerprint": fingerprint,
        "git_commit": get_git_commit(),
        "validation_metrics": metrics,
    }

    log_run(run, config.runs_dir)

    return run


def run_baseline(config: Config):
    _, metrics, fingerprint = train_baseline(config)

    run = {
        "config": {
            **asdict(config),
            "model_type": "baseline",
        },
        "data_fingerprint": fingerprint,
        "git_commit": get_git_commit(),
        "validation_metrics": metrics,
    }

    log_run(run, config.runs_dir)

    return run
