import io
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from mlops.data import prepare_data, read_s3_csv, temporal_split


def test_read_s3_csv(monkeypatch, raw_data):
    for name, value in {
        "AWS_ACCESS_KEY_ID": "test-key", "AWS_SECRET_ACCESS_KEY": "test-secret",
        "S3_ENDPOINT_URL": "https://s3.invalid", "AWS_DEFAULT_REGION": "test-region",
        "S3_BUCKET": "test-bucket", "S3_KEY": "prepared/test.csv",
    }.items():
        monkeypatch.setenv(name, value)
    client = Mock()
    client.get_object.return_value = {"Body": io.BytesIO(raw_data.to_csv(index=False).encode())}
    constructor = Mock(return_value=client)
    monkeypatch.setattr("mlops.data.boto3.client", constructor)

    result = read_s3_csv()

    pd.testing.assert_frame_equal(result, raw_data)
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/test.csv")
    assert constructor.call_args.kwargs["endpoint_url"] == "https://s3.invalid"
    assert constructor.call_args.kwargs["aws_access_key_id"] == "test-key"


def test_prepare_data_removes_duplicates_without_mutating_input(raw_data):
    source = pd.concat([raw_data, raw_data.iloc[[0]]], ignore_index=True)
    original = source.copy(deep=True)
    result = prepare_data(source)

    assert len(result) == len(raw_data)
    assert not result.duplicated(["listing_id", "snapshot_date"]).any()
    assert pd.api.types.is_datetime64_any_dtype(result.snapshot_date)
    pd.testing.assert_frame_equal(source, original)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_prepare_data_rejects_invalid_price(raw_data, value):
    raw_data.loc[0, "price"] = value
    with pytest.raises(ValueError, match="price must be finite and positive"):
        prepare_data(raw_data)


def test_prepare_data_requires_feature_columns(raw_data):
    with pytest.raises(ValueError, match="missing columns"):
        prepare_data(raw_data.drop(columns="beds"))


def test_prepare_data_rejects_conflicting_snapshots(raw_data):
    conflict = raw_data.iloc[[0]].copy()
    conflict["price"] += 1
    with pytest.raises(ValueError, match="conflicting rows"):
        prepare_data(pd.concat([raw_data, conflict], ignore_index=True))


def test_temporal_split_uses_future_snapshot(raw_data):
    train, test = temporal_split(prepare_data(raw_data))
    assert len(train) == 8 and len(test) == 4
    assert train.snapshot_date.max() < test.snapshot_date.min()
    assert test.snapshot_date.eq(pd.Timestamp("2026-09-17")).all()
    assert set(train.listing_id) == set(test.listing_id)


@pytest.mark.parametrize("cutoff", ["2026-01-01", "2027-01-01"])
def test_temporal_split_rejects_empty_partition(raw_data, cutoff):
    with pytest.raises(ValueError, match="both temporal splits"):
        temporal_split(prepare_data(raw_data), cutoff)
