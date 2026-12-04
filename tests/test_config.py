import pytest

from stationwatch.config import Config, load_config


@pytest.mark.parametrize(
    "env_seed, override_seed, expected_seed",
    [
        (None, None, 50),
        ("70", None, 70),
        ("70", 100, 100),
    ],
)
def test_config_precedence(
    tmp_path, monkeypatch, env_seed, override_seed, expected_seed
):
    config_file = tmp_path / "test.yaml"
    config_file.write_text("seed: 50\n", encoding="utf-8")

    monkeypatch.delenv("STATIONWATCH_SEED", raising=False)

    if env_seed is not None:
        monkeypatch.setenv("STATIONWATCH_SEED", env_seed)

    overrides = {}

    if override_seed is not None:
        overrides["seed"] = override_seed

    config = load_config(config_file, overrides)

    assert config.seed == expected_seed


def test_invalid_threshold():
    with pytest.raises(ValueError, match="threshold"):
        Config(threshold=5)


def test_invalid_model_type():
    with pytest.raises(ValueError, match="model_type"):
        Config(model_type="unknown")


def test_invalid_data_type():
    with pytest.raises(ValueError, match="logistic_c"):
        Config(logistic_c="hello")


def test_unknown_setting():
    with pytest.raises(ValueError, match="Unknown configuration setting"):
        load_config(overrides={"sead": 100})
