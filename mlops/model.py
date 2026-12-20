import pickle
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from mlops.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(
            handle_unknown="ignore", min_frequency=5, sparse_output=False,
        ), CATEGORICAL_FEATURES),
    ])


def make_regressor(name="random_forest_log", **forest_params):
    if name == "median":
        return DummyRegressor(strategy="median")
    parameters = {
        "n_estimators": 200, "max_depth": 18, "min_samples_leaf": 3,
        "random_state": 42, "n_jobs": 2,
    }
    parameters.update(forest_params)
    forest = RandomForestRegressor(**parameters)
    if name == "random_forest":
        return forest
    if name == "random_forest_log":
        return TransformedTargetRegressor(
            regressor=forest, func=np.log1p, inverse_func=np.expm1,
        )
    raise ValueError(f"unknown model: {name}")


def regression_metrics(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def make_pipeline(name="random_forest_log", **forest_params):
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", make_regressor(name, **forest_params)),
    ])


def save_pipeline(pipeline, path="artifacts/model.pkl"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(pipeline, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_pipeline(path="artifacts/model.pkl"):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)
