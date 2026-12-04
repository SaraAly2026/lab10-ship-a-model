# StationWatch - v0002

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
| accuracy | 0.7567 |
| precision | 0.5094 |
| recall | 0.9007 |
| f1 | 0.6507 |
| f2 | 0.7807 |

### Final test metrics

| Metric | Value |
|---|---:|
| accuracy | 0.7833 |
| precision | 0.5417 |
| recall | 0.9040 |
| f1 | 0.6774 |
| f2 | 0.7973 |

The held-out test set was evaluated once.

- Missed empty stations: 29
- False alarms: 231

## Limits

- Trained on synthetic data, not real station records.
- Performance on real stations has not been verified.
- False alarms may increase unnecessary restocking.
- Missed predictions may leave customers without bikes.
- Predictions should support, not replace, human decisions.
