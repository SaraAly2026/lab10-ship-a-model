from stationwatch.config import Config
from stationwatch.data import data_fingerprint, split_data


def test_split_sizes():
    train, val, test = split_data(Config())

    assert len(train) == 3600
    assert len(val) == 1200
    assert len(test) == 1200


def test_split_no_overlap():
    train, val, test = split_data(Config())

    assert set(train.index).isdisjoint(val.index)
    assert set(train.index).isdisjoint(test.index)
    assert set(val.index).isdisjoint(test.index)


def test_same_seed_same_fingerprint():
    train1, _, _ = split_data(Config(seed=42))
    train2, _, _ = split_data(Config(seed=42))

    assert data_fingerprint(train1) == data_fingerprint(train2)


def test_different_seed_different_fingerprint():
    train1, _, _ = split_data(Config(seed=42))
    train2, _, _ = split_data(Config(seed=70))

    assert data_fingerprint(train1) != data_fingerprint(train2)


def test_test_set_remains_fixed():
    train1, val1, test1 = split_data(Config(seed=42))
    train2, val2, test2 = split_data(Config(seed=70))

    assert set(test1.index) == set(test2.index)

    assert set(train1.index) != set(train2.index)
    assert set(val1.index) != set(val2.index)

    assert set(train2.index).isdisjoint(test1.index)
    assert set(val2.index).isdisjoint(test1.index)
