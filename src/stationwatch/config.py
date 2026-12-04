import math
import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_n_estimators: int = 100
    forest_max_depth: int = 10
    threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a valid non-negative integer")

        if self.model_type not in ("logistic", "forest"):
            raise ValueError("model_type must be logistic or forest")

        if (
            type(self.logistic_c) not in (int, float)
            or not math.isfinite(self.logistic_c)
            or self.logistic_c <= 0
        ):
            raise ValueError("logistic_c must be a positive finite number")

        if type(self.forest_n_estimators) is not int or self.forest_n_estimators < 1:
            raise ValueError("forest_n_estimators must be a positive integer")

        if type(self.forest_max_depth) is not int or self.forest_max_depth < 1:
            raise ValueError("forest_max_depth must be a positive integer")

        if type(self.threshold) not in (int, float) or not 0 < self.threshold < 1:
            raise ValueError("threshold must be a number between 0 and 1")

        if not isinstance(self.runs_dir, str) or not self.runs_dir.strip():
            raise ValueError("runs_dir must be a non-empty string")

        if not isinstance(self.registry_dir, str) or not self.registry_dir.strip():
            raise ValueError("registry_dir must be a non-empty string")


def load_config(config_path=None, overrides=None):
    settings = {}

    if config_path is not None:
        with Path(config_path).open(encoding="utf-8") as file:
            settings = yaml.safe_load(file)

        if settings is None:
            settings = {}

        if not isinstance(settings, dict):
            raise ValueError("YAML configuration must be a mapping")

    for key, value in os.environ.items():
        if key.startswith("STATIONWATCH_"):
            setting_name = key.removeprefix("STATIONWATCH_").lower()
            settings[setting_name] = yaml.safe_load(value)

    if overrides is not None:
        settings.update(overrides)

    valid_settings = {field.name for field in fields(Config)}

    for key in settings:
        if key not in valid_settings:
            raise ValueError(f"Unknown configuration setting: {key}")

    return Config(**settings)
