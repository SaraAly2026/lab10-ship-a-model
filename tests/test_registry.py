import pytest

from stationwatch.registry import load_model, save_model


def test_registry_versions(tmp_path):
    model1 = {"name": "first_model"}
    model2 = {"name": "second_model"}

    version1 = save_model(model1, {}, tmp_path)
    version2 = save_model(model2, {}, tmp_path)

    assert version1.name == "v0001"
    assert version2.name == "v0002"

    loaded1, metadata1 = load_model(tmp_path, "v0001")
    loaded2, metadata2 = load_model(tmp_path, "latest")

    assert loaded1 == model1
    assert loaded2 == model2

    assert metadata1["version"] == "v0001"
    assert metadata2["version"] == "v0002"


def test_corrupted_model_is_rejected(tmp_path, monkeypatch):
    model = {"name": "test_model"}

    version_dir = save_model(model, {}, tmp_path)

    model_path = version_dir / "model.joblib"

    model_path.write_bytes(b"corrupted model")

    def forbidden_load(*args, **kwargs):
        pytest.fail("Corrupted model must not be loaded")

    monkeypatch.setattr(
        "stationwatch.registry.joblib.load",
        forbidden_load,
    )

    with pytest.raises(ValueError, match="integrity check failed"):
        load_model(tmp_path, "v0001")
