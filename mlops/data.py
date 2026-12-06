import os

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config


NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"


def read_s3_csv():
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=Config(
            proxies={}, connect_timeout=15, read_timeout=60,
            retries={"mode": "standard", "total_max_attempts": 2},
        ),
    )
    response = client.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/listings.csv"),
    )
    with response["Body"] as body:
        return pd.read_csv(body, dtype={"listing_id": "string"}, low_memory=False)


def prepare_data(frame):
    missing = set(FEATURES + [TARGET, "listing_id", "snapshot_date"]) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    frame = frame.drop_duplicates().copy()
    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"], errors="raise")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="raise")
    if frame[["listing_id", "snapshot_date"]].isna().any().any():
        raise ValueError("listing_id and snapshot_date must be present")
    if not np.isfinite(frame[TARGET]).all() or frame[TARGET].le(0).any():
        raise ValueError("price must be finite and positive")
    if frame.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("conflicting rows for the same listing_id and snapshot_date")
    return frame.sort_values(["snapshot_date", "listing_id"]).reset_index(drop=True)


def temporal_split(frame, test_start="2026-09-17"):
    cutoff = pd.Timestamp(test_start)
    train = frame.loc[frame["snapshot_date"] < cutoff].copy()
    test = frame.loc[frame["snapshot_date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("both temporal splits must contain rows")
    return train, test
