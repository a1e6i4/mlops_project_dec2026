from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops.api import app
from mlops.data import FEATURES


def test_predict_returns_ordered_batch(api_client, payload, fitted_pipeline):
    client, loader = api_client
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    prediction = response.json()["predictions"]
    assert len(prediction) == len(payload["instances"])
    expected = fitted_pipeline.predict(pd.DataFrame(payload["instances"], columns=FEATURES))
    np.testing.assert_allclose(prediction, expected)
    client.post("/predict", json=payload)
    loader.assert_called_once_with("unused/model.pkl")


@pytest.mark.parametrize("case", ["empty", "missing_feature", "negative_beds", "extra_target"])
def test_predict_rejects_invalid_input(api_client, payload, case):
    client, _ = api_client
    invalid = deepcopy(payload)
    if case == "empty":
        invalid["instances"] = []
    elif case == "missing_feature":
        invalid["instances"][0].pop("latitude")
    elif case == "negative_beds":
        invalid["instances"][0]["beds"] = -1
    else:
        invalid["instances"][0]["price"] = 100
    assert client.post("/predict", json=invalid).status_code == 422


def test_api_startup_requires_saved_model(monkeypatch):
    loader = Mock(side_effect=FileNotFoundError("missing model"))
    monkeypatch.setattr("mlops.api.load_pipeline", loader)
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass
