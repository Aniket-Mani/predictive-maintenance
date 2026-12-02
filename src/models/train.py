
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor

from src.data.load_data import load_fd001
from src.data.preprocess import add_rul_labels, cap_rul, FEATURES
from src.evaluation.metrics import evaluate_regression


def run_baselines():
    train, _, _ = load_fd001()
    train = add_rul_labels(train)

    # Split by engine
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, val_idx = next(
        splitter.split(train, groups=train["unit"])
    )

    train_data = train.iloc[train_idx].copy()
    val_data = train.iloc[val_idx].copy()

    feature_cols = ["cycle"] + FEATURES

    X_train = train_data[feature_cols]
    X_val = val_data[feature_cols]

    y_train = cap_rul(train_data)["RUL"]
    y_val = val_data["RUL"]

    models = {
        "Linear Regression": make_pipeline(
            StandardScaler(),
            LinearRegression(),
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),

        "XGBoost": XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        # Original model predictions
        predictions = model.predict(X_val).clip(min=0)

        # Evaluation A: capped target
        y_val_capped = cap_rul(val_data)["RUL"]
        predictions_capped = predictions.clip(max=125)

        capped_metrics = evaluate_regression(
            y_val_capped,
            predictions_capped,
        )

        # Evaluation B: uncapped actual RUL
        uncapped_mae = mean_absolute_error(
            y_val,
            predictions,
        )

        uncapped_rmse = mean_squared_error(
            y_val,
            predictions,
        ) ** 0.5

        result = {
            "Model": name,
            "Capped_MAE": capped_metrics["MAE"],
            "Capped_RMSE": capped_metrics["RMSE"],
            "Capped_NASA_Score": capped_metrics["NASA_Score"],
            "Uncapped_MAE": uncapped_mae,
            "Uncapped_RMSE": uncapped_rmse,
        }

        results.append(result)

        print(result)

    results_df = pd.DataFrame(results)

    return results_df, models


if __name__ == "__main__":
    results, models = run_baselines()

    print("\n========== BASELINE RESULTS ==========")
    print(results.to_string(index=False))
