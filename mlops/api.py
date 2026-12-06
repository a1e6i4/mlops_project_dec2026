import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from mlops.data import FEATURES
from mlops.model import load_pipeline


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, gt=0)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[Listing] = Field(min_length=1)


class PredictionResponse(BaseModel):
    predictions: list[float]


@asynccontextmanager
async def lifespan(app):
    app.state.pipeline = load_pipeline(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    yield
    del app.state.pipeline


app = FastAPI(title="Airbnb price prediction", lifespan=lifespan)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    frame = pd.DataFrame([item.model_dump() for item in payload.instances], columns=FEATURES)
    prediction = request.app.state.pipeline.predict(frame)
    return {"predictions": prediction.tolist()}
