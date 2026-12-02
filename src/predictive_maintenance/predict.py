
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor

from src.data.load_data import load_fd001
from src.data.preprocess import (
    FEATURES,
    add_rul_labels,
    cap_rul,
    add_rolling_features,
)
from src.evaluation.metrics import evaluate_regression


RUL_CAP = 125
RANDOM_STATE = 42
MODEL_PATH = Path("models/xgb_fd001.json")


def build_model():
    return XGBRegressor(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=5,
        reg_lambda=5,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def prepare_features(train, test):
    train = cap_rul(add_rul_labels(train), RUL_CAP)

    train = add_rolling_features(train)
    test = add_rolling_features(test)

    rolling_features = [
        col for col in train.columns
        if "_mean_" in col or "_std_" in col
    ]

    feature_columns = ["cycle"] + FEATURES + rolling_features

    test_last = (
        test.sort_values(["unit", "cycle"])
        .groupby("unit")
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )

    X_train = train[feature_columns]
    y_train = train["RUL"]
    X_test = test_last[feature_columns]

    return X_train, y_train, X_test, test_last


def main():
    # Load dataset
    train, test, test_rul = load_fd001()

    # Prepare features
    X_train, y_train, X_test, test_last = prepare_features(
        train, test
    )

    # Train final model
    model = build_model()
    model.fit(X_train, y_train)

    # Save trained model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))

    # Generate predictions
    predictions = np.clip(
        model.predict(X_test),
        0,
        RUL_CAP,
    )

    actual = test_rul.iloc[:, 0].to_numpy()

    # Evaluate
    metrics = evaluate_regression(actual, predictions)

    print("\nFD001 TEST RESULTS")
    print(f"Engines: {len(actual)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"MAE: {metrics['MAE']:.3f}")
    print(f"RMSE: {metrics['RMSE']:.3f}")
    print(f"NASA Score: {metrics['NASA_Score']:.3f}")
    print(f"Saved model: {MODEL_PATH}")

    # Prediction report
    comparison = pd.DataFrame({
        "unit": test_last["unit"].to_numpy(),
        "actual_RUL": actual,
        "predicted_RUL": np.round(predictions, 2),
    })

    comparison["error"] = (
        comparison["predicted_RUL"] - comparison["actual_RUL"]
    )

    comparison["absolute_error"] = comparison["error"].abs()

    print("\nWORST 10 PREDICTIONS")
    print(
        comparison.nlargest(10, "absolute_error")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
