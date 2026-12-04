# StationWatch – Operational Handover Report

## Selected Model and Deployment

The selected model is Logistic Regression, registered as version v0002, with a regularization parameter C of 10 and a classification threshold of 0.15. The application can be launched from the project root using PowerShell:

```powershell
$env:MODEL_VERSION = "v0002"
python -m stationwatch.cli serve
```

## Model Selection and Performance

F2 was selected as the primary evaluation metric because missing a potential bike shortage is more costly than generating an unnecessary restocking alert.

The majority-class baseline achieved a validation F2 score of zero despite achieving approximately 74.83% accuracy. This demonstrates why accuracy alone is insufficient.

Logistic Regression achieved a validation F2 of 0.7807, compared with 0.7794 for the alternative Logistic Regression configuration and 0.7709 for the leading Random Forest configuration. These results were close, so the simpler Logistic Regression model was selected.

Across seeds 42, 70, and 100, the selected configuration achieved a mean validation F2 of 0.7970, ranging from 0.7807 to 0.8097.

The final test set was evaluated once after model selection. The model achieved 78.33% accuracy, 90.40% recall, and an F2 score of 0.7973. It missed 29 actual shortages and generated 231 false alarms, highlighting the operational trade-off hidden by accuracy alone.

## Reproducibility and Reliability

The model registry stores configuration settings, training data fingerprints, library versions, evaluation metrics, and model file hashes. Hash verification is performed before loading registered models.

Experiment and stability reports can be regenerated using:

```bash
python -m stationwatch.cli sweep
python -m stationwatch.cli stability
```

The original final test results are preserved in `reports/final.json`.

The application passed manual checks for valid predictions, invalid inputs, missing values, and unavailable model versions. Additionally, 22 automated tests passed.

## Limitations and Recommendations

The model was trained on synthetic data and has not been validated using real station operations. Its probability estimates should therefore be interpreted cautiously.

Before operational deployment, the team should validate the model against real station records, monitor missed shortages and false alarms, and assess whether the selected threshold provides an acceptable balance between customer availability and restocking costs.