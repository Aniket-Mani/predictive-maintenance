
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


def run_feature_ablation():
    train, test, _ = load_fd001()
    train = add_rul_labels(train)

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

    # Simulate truncated histories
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

        cutoff = min(
            int(observed_length),
            int(engine["cycle"].max()) - 1,
        )

        observation = engine[
            engine["cycle"] == cutoff
        ]

        validation_rows.append(observation.iloc[0])

    validation = pd.DataFrame(validation_rows)

    # Feature groups
    sensor_features = [
        feature for feature in FEATURES
        if feature.startswith("sensor_")
    ]

    feature_groups = {
        "Cycle only": ["cycle"],
        "Sensors only": sensor_features,
        "Cycle + sensors": ["cycle"] + sensor_features,
    }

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

    y_train = cap_rul(train_data)["RUL"]
    y_val = validation["RUL"].to_numpy()

    results = []

    for feature_group, columns in feature_groups.items():

        X_train = train_data[columns]
        X_val = validation[columns]

        for model_name, model in models.items():

            model.fit(X_train, y_train)

            predictions = model.predict(X_val).clip(min=0)
            predictions_capped = predictions.clip(max=125)
            targets_capped = np.minimum(y_val, 125)

            metrics = evaluate_regression(
                targets_capped,
                predictions_capped,
            )

            results.append({
                "Feature_Group": feature_group,
                "Model": model_name,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "NASA_Score": metrics["NASA_Score"],
                "Uncapped_MAE": mean_absolute_error(
                    y_val, predictions
                ),
            })

    results_df = pd.DataFrame(results)

    print("\nFEATURE ABLATION RESULTS")
    print(
        results_df.sort_values("MAE").to_string(index=False)
    )

    return results_df


if __name__ == "__main__":
    run_feature_ablation()
