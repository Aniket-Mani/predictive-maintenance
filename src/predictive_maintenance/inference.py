
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data.load_data import load_fd001
from src.data.preprocess import FEATURES, add_rolling_features
from src.evaluation.metrics import evaluate_regression


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "xgb_fd001.json"

RUL_CAP = 125

ROLLING_FEATURES = [
    f"sensor_{sensor}_"
    for sensor in []
]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Run src.predictive_maintenance.predict first."
        )

    model = XGBRegressor()
    model.load_model(str(MODEL_PATH))
    return model


def validate_input(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required_columns = ["unit", "cycle"] + FEATURES
    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data.empty:
        raise ValueError("Input data is empty.")

    if data[required_columns].isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not np.isfinite(
        data[required_columns].select_dtypes(include=np.number)
    ).all().all():
        raise ValueError("Input contains non-finite numeric values.")


def prepare_inference_features(data):
    validate_input(data)

    data = data.copy()
    data = add_rolling_features(data)

    rolling_features = [
        column for column in data.columns
        if "_mean_" in column or "_std_" in column
    ]

    feature_columns = ["cycle"] + FEATURES + rolling_features

    latest_readings = (
        data.sort_values(["unit", "cycle"])
        .groupby("unit")
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )

    return latest_readings[feature_columns], latest_readings["unit"]


def predict_rul(sensor_data):
    model = load_model()

    X, engine_ids = prepare_inference_features(sensor_data)

    predictions = np.clip(
        model.predict(X),
        0,
        RUL_CAP,
    )

    return pd.DataFrame({
        "unit": engine_ids.to_numpy(),
        "predicted_RUL": np.round(predictions, 2),
    })


def main():
    # Load FD001 test data only for demonstration.
    # No model training takes place here.
    _, test, actual_rul = load_fd001()

    predictions = predict_rul(test)

    actual = actual_rul.iloc[:, 0].to_numpy()
    predicted = predictions["predicted_RUL"].to_numpy()

    metrics = evaluate_regression(actual, predicted)

    print("\nINFERENCE RESULTS")
    print(f"Engines: {len(predictions)}")
    print(f"MAE: {metrics['MAE']:.3f}")
    print(f"RMSE: {metrics['RMSE']:.3f}")
    print(f"NASA Score: {metrics['NASA_Score']:.3f}")

    print("\nPREDICTIONS")
    print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
