
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.data.load_data import load_fd001
from src.data.preprocess import add_rul_labels, cap_rul, FEATURES
from src.evaluation.metrics import evaluate_regression


def run_truncated_validation():
    train, test, _ = load_fd001()
    train = add_rul_labels(train)

    # Split complete engines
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

    # Training features
    feature_cols = ["cycle"] + FEATURES

    X_train = train_data[feature_cols]
    y_train = cap_rul(train_data)["RUL"]

    # Simulate test observation lengths
    test_lengths = (
        test.groupby("unit")["cycle"]
        .max()
        .sort_index()
        .to_numpy()
    )

    rng = np.random.default_rng(42)

    sampled_lengths = rng.choice(
        test_lengths,
        size=val_data["unit"].nunique(),
        replace=True,
    )

    validation_rows = []

    for unit, observed_length in zip(
        sorted(val_data["unit"].unique()),
        sampled_lengths,
    ):
        engine = val_data[val_data["unit"] == unit]

        total_lifetime = int(engine["cycle"].max())

        # Ensure there is at least one hidden future cycle
        cutoff = min(int(observed_length), total_lifetime - 1)

        observation = engine[
            engine["cycle"] == cutoff
        ].copy()

        if observation.empty:
            raise ValueError(
                f"Could not find cycle {cutoff} for engine {unit}"
            )

        validation_rows.append(observation.iloc[0])

    validation = pd.DataFrame(validation_rows)

    X_val = validation[feature_cols]
    y_val = validation["RUL"].to_numpy()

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
        model.fit(X_train, y_train)

        predictions = model.predict(X_val).clip(min=0)

        capped_predictions = predictions.clip(max=125)
        capped_targets = np.minimum(y_val, 125)

        capped_metrics = evaluate_regression(
            capped_targets,
            capped_predictions,
        )

        results.append({
            "Model": name,
            "Capped_MAE": capped_metrics["MAE"],
            "Capped_RMSE": capped_metrics["RMSE"],
            "NASA_Score": capped_metrics["NASA_Score"],
            "Uncapped_MAE": mean_absolute_error(
                y_val, predictions
            ),
            "Uncapped_RMSE": mean_squared_error(
                y_val, predictions
            ) ** 0.5,
        })

    results_df = pd.DataFrame(results)

    print("\nTRUNCATED-HISTORY VALIDATION")
    print(f"Validation engines: {len(validation)}")
    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":
    run_truncated_validation()
