# StationWatch - v0001

## Intended use

Predict whether a bike station will run out of bikes within the next hour.
Support station restocking decisions.

## Model

- Model type: logistic
- Threshold: 0.15
- Random seed: 42

## Data

- Synthetic dataset: 6,000 station-hour records.
- Training: 60%, validation: 20%, test: 20%.
- Training fingerprint: 2985b1501ec4d17ea5b1e5237b342b11e8e5f56bcf59e211edeae1af6d5d9030

## Results

### Baseline validation metrics

| Metric | Value |
|---|---:|
| accuracy | 0.7483 |
| precision | 0.0000 |
| recall | 0.0000 |
| f1 | 0.0000 |
| f2 | 0.0000 |

### Model validation metrics

| Metric | Value |
|---|---:|
| accuracy | 0.7542 |
| precision | 0.5065 |
| recall | 0.9007 |
| f1 | 0.6484 |
| f2 | 0.7794 |

This candidate was not evaluated on the test set.

## Limits

- Trained on synthetic data, not real station records.
- Performance on real stations has not been verified.
- False alarms may increase unnecessary restocking.
- Missed predictions may leave customers without bikes.
- Predictions should support, not replace, human decisions.
