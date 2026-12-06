import argparse
import json
import os

from mlops.data import FEATURES, TARGET, prepare_data, read_s3_csv, temporal_split
from mlops.model import make_pipeline, regression_metrics, save_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    args = parser.parse_args()

    data = prepare_data(read_s3_csv())
    train, test = temporal_split(data)
    pipeline = make_pipeline()
    pipeline.fit(train[FEATURES], train[TARGET])
    metrics = regression_metrics(test[TARGET], pipeline.predict(test[FEATURES]))
    path = save_pipeline(pipeline, args.model_path)
    print(json.dumps({
        "train_rows": len(train), "test_rows": len(test),
        "model_path": str(path), **metrics,
    }), flush=True)


if __name__ == "__main__":
    main()
