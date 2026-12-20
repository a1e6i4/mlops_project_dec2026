from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops.api import app
from mlops.data import FEATURES, TARGET, prepare_data, temporal_split
from mlops.model import make_pipeline


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("boto3.client", Mock(side_effect=AssertionError("unexpected S3 access")))


@pytest.fixture
def raw_data():
    rows = []
    for i in range(12):
        rows.append({
            "listing_id": str(i % 4),
            "snapshot_date": ["2026-03-21", "2026-06-19", "2026-09-17"][i // 4],
            "latitude": 51.5 + i / 10000,
            "longitude": -0.1 - i / 10000,
            "accommodates": 1 + i % 4,
            "bathrooms": np.nan if i in [1, 5] else 1 + i % 2,
            "bedrooms": np.nan if i == 2 else 1 + i % 2,
            "beds": np.nan if i in [3, 9] else 1 + i % 3,
            "minimum_nights": np.nan if i == 6 else 1 + i % 3,
            "neighbourhood_cleansed": ["Westminster", "Camden", "Lambeth"][i % 3],
            "property_type": ["Entire rental unit", "Private room in home"][i % 2],
            "room_type": ["Entire home/apt", "Private room"][i % 2],
            "price": 80.0 + 25 * i,
        })
    return pd.DataFrame(rows).astype({"listing_id": "string"})


@pytest.fixture
def fitted_pipeline(raw_data):
    train, _ = temporal_split(prepare_data(raw_data))
    pipeline = make_pipeline(n_estimators=5, max_depth=3, min_samples_leaf=1, n_jobs=1)
    return pipeline.fit(train[FEATURES], train[TARGET])


@pytest.fixture
def payload(raw_data):
    frame = raw_data[FEATURES].head(3).astype(object)
    return {"instances": frame.where(frame.notna(), None).to_dict(orient="records")}


@pytest.fixture
def api_client(monkeypatch, fitted_pipeline):
    loader = Mock(return_value=fitted_pipeline)
    monkeypatch.setenv("MODEL_PATH", "unused/model.pkl")
    monkeypatch.setattr("mlops.api.load_pipeline", loader)
    with TestClient(app) as client:
        yield client, loader
