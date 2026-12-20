from unittest.mock import Mock

import numpy as np
from sklearn.pipeline import Pipeline

from mlops.data import FEATURES, NUMERIC_FEATURES, prepare_data, temporal_split
from mlops.model import load_pipeline, save_pipeline


def test_pipeline_handles_missing_and_unseen_values(raw_data, fitted_pipeline):
    train, test = temporal_split(prepare_data(raw_data))
    examples = test[FEATURES].head(2).copy()
    examples["property_type"] = "new property type"
    examples["beds"] = np.nan
    processor = fitted_pipeline.named_steps["preprocessor"]
    imputer = processor.named_transformers_["numeric"]
    medians = imputer.statistics_.copy()

    transformed = processor.transform(examples)
    prediction = fitted_pipeline.predict(examples)

    assert len(prediction) == len(examples)
    assert np.isfinite(prediction).all() and np.isfinite(transformed).all()
    assert transformed.shape[1] == fitted_pipeline.named_steps["model"].regressor_.n_features_in_
    np.testing.assert_allclose(medians, train[NUMERIC_FEATURES].median().to_numpy())
    np.testing.assert_array_equal(imputer.statistics_, medians)


def test_pipeline_pickle_roundtrip(tmp_path, raw_data, fitted_pipeline, monkeypatch):
    examples = raw_data[FEATURES].tail(3)
    expected = fitted_pipeline.predict(examples)
    monkeypatch.setattr("sklearn.ensemble.RandomForestRegressor.fit", Mock(side_effect=AssertionError("unexpected fit")))

    path = save_pipeline(fitted_pipeline, tmp_path / "models/model.pkl")
    restored = load_pipeline(path)

    assert path.is_file() and isinstance(restored, Pipeline)
    np.testing.assert_allclose(restored.predict(examples), expected)
