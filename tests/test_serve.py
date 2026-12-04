import pytest

from stationwatch.registry import load_model
from stationwatch.serve import predict


@pytest.fixture
def valid_inputs():
    return {
        "hour": 17,
        "weekday": 2,
        "temp_c": 22.0,
        "rain_mm": 0.0,
        "capacity": 25,
        "bikes_now": 3,
        "event_nearby": 1,
        "minutes_since_restock": 120,
    }


@pytest.fixture
def registered_model():
    return load_model("registry", "v0002")


def test_valid_prediction(registered_model, valid_inputs):
    model, metadata = registered_model

    result = predict(model, metadata, valid_inputs)

    assert 0 <= result["probability"] <= 1
    assert result["probability"] == pytest.approx(0.8883, abs=0.0001)
    assert result["prediction"] == 1
    assert result["threshold"] == 0.15
    assert result["model_version"] == "v0002"


@pytest.mark.parametrize(
    "feature, value, message",
    [
        ("hour", 30, "Hour must be between 5 and 22"),
        ("bikes_now", 30, "Bikes must be between 0 and capacity"),
        ("temp_c", None, "Missing input: temp_c"),
    ],
)
def test_invalid_inputs(
    registered_model,
    valid_inputs,
    feature,
    value,
    message,
):
    model, metadata = registered_model

    valid_inputs[feature] = value

    with pytest.raises(ValueError, match=message):
        predict(model, metadata, valid_inputs)
