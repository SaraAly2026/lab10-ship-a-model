import math
import os

import gradio as gr
import pandas as pd

from stationwatch.registry import load_model

FEATURES = [
    "hour",
    "weekday",
    "temp_c",
    "rain_mm",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
]


def load_registered_model():
    registry_root = os.getenv("MODEL_ROOT", "registry")
    model_version = os.getenv("MODEL_VERSION", "latest")

    return load_model(registry_root, model_version)


def validate_inputs(inputs):
    for feature in FEATURES:
        if feature not in inputs or inputs[feature] is None:
            raise ValueError(f"Missing input: {feature}")

    for feature in FEATURES:
        value = inputs[feature]

        if not isinstance(value, (int, float)):
            raise ValueError(f"{feature} must be numeric")

        if not math.isfinite(value):
            raise ValueError(f"{feature} must be finite")

    integer_features = [
        "hour",
        "weekday",
        "capacity",
        "bikes_now",
        "event_nearby",
        "minutes_since_restock",
    ]

    for feature in integer_features:
        if inputs[feature] % 1 != 0:
            raise ValueError(f"{feature} must be a whole number")

    if not -50 <= inputs["temp_c"] <= 60:
        raise ValueError("Temperature must be between -50 and 60")

    if not 5 <= inputs["hour"] <= 22:
        raise ValueError("Hour must be between 5 and 22")

    if not 0 <= inputs["weekday"] <= 6:
        raise ValueError("Weekday must be between 0 and 6")

    if inputs["rain_mm"] < 0:
        raise ValueError("Rain cannot be negative")

    if inputs["capacity"] <= 0:
        raise ValueError("Capacity must be positive")

    if not 0 <= inputs["bikes_now"] <= inputs["capacity"]:
        raise ValueError("Bikes must be between 0 and capacity")

    if inputs["event_nearby"] not in (0, 1):
        raise ValueError("Event nearby must be 0 or 1")

    if inputs["minutes_since_restock"] < 0:
        raise ValueError("Minutes since restock cannot be negative")


def predict(model, metadata, inputs):
    validate_inputs(inputs)

    input_df = pd.DataFrame(
        [inputs],
        columns=FEATURES,
    )

    probability = float(model.predict_proba(input_df)[0, 1])

    threshold = metadata["config"]["threshold"]

    prediction = int(probability >= threshold)

    return {
        "probability": probability,
        "prediction": prediction,
        "threshold": threshold,
        "model_version": metadata["version"],
    }


def build_app(model, metadata):
    def predict_station(
        hour,
        weekday,
        temp_c,
        rain_mm,
        capacity,
        bikes_now,
        event_nearby,
        minutes_since_restock,
    ):
        inputs = dict(
            zip(
                FEATURES,
                [
                    hour,
                    weekday,
                    temp_c,
                    rain_mm,
                    capacity,
                    bikes_now,
                    event_nearby,
                    minutes_since_restock,
                ],
                strict=True,
            )
        )

        try:
            result = predict(model, metadata, inputs)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

        risk = "High risk" if result["prediction"] == 1 else "Low risk"

        return (
            f"{result['probability']:.2%}",
            risk,
        )

    return gr.Interface(
        fn=predict_station,
        inputs=[
            gr.Number(label="Hour (5-22)", value=17),
            gr.Number(label="Weekday (0-6)", value=2),
            gr.Number(label="Temperature (C)", value=22),
            gr.Number(label="Rain (mm)", value=0),
            gr.Number(label="Station capacity", value=25),
            gr.Number(label="Bikes available", value=3),
            gr.Number(label="Event nearby (0 or 1)", value=1),
            gr.Number(label="Minutes since restock", value=120),
        ],
        outputs=[
            gr.Textbox(label="Probability of running empty"),
            gr.Textbox(label="Risk classification"),
        ],
        title="StationWatch",
        description=(
            "Predict whether a station will run out of bikes "
            "within the next hour. "
            f"Model: {metadata['version']}. "
            f"Threshold: {metadata['config']['threshold']}"
        ),
    )


def main():
    model, metadata = load_registered_model()

    print(f"Loaded model: {metadata['version']}")

    app = build_app(model, metadata)

    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()
