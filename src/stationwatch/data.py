import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import TARGET, make_station_hours
from stationwatch.config import Config


def explore_data():
    df = make_station_hours()

    print("Dataset shape:")
    print(df.shape)

    print("\nFirst five rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTarget distribution:")
    print(df[TARGET].value_counts())

    print("\nTarget percentages:")
    print(df[TARGET].value_counts(normalize=True) * 100)


def split_data(config: Config):
    df = make_station_hours()

    train, remaining = train_test_split(
        df,
        test_size=0.4,
        random_state=42,
        stratify=df[TARGET],
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=42,
        stratify=remaining[TARGET],
    )

    if config.seed != 42:
        development = pd.concat([train, validation])

        train, validation = train_test_split(
            development,
            test_size=0.25,
            random_state=config.seed,
            stratify=development[TARGET],
        )

    return train, validation, test


def data_fingerprint(train):
    data_bytes = train.sort_index().to_csv(index=True).encode("utf-8")

    return hashlib.sha256(data_bytes).hexdigest()


if __name__ == "__main__":
    explore_data()
