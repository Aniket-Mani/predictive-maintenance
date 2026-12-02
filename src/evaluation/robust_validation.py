
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
N_SPLITS = 5
OBSERVATIONS_PER_ENGINE = 3
RANDOM_STATE = 42



def build_models():
    return {
        "XGB_1": XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGB_2": XGBRegressor(
            n_estimators=700,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=2,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGB_3": XGBRegressor(
            n_estimators=700,
            max_depth=6,
            learning_rate=0.02,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=2,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGB_4": XGBRegressor(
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
        ),
    }



def sample_validation_rows(validation_data, test_lengths, rng):
    rows = []

    for unit, engine in validation_data.groupby("unit"):
        engine = engine.sort_values("cycle")
        lifetime = int(engine["cycle"].max())

        # Sample realistic observation lengths from the test engines.
        valid_lengths = test_lengths[test_lengths < lifetime]

        if len(valid_lengths) == 0:
            continue

        count = min(OBSERVATIONS_PER_ENGINE, len(valid_lengths))
        cutoffs = rng.choice(valid_lengths, size=count, replace=False)

        for cutoff in cutoffs:
            observed = engine[engine["cycle"] == cutoff]

            if observed.empty:
                continue

            row = observed.iloc[-1].copy()
            row["RUL"] = lifetime - cutoff
            rows.append(row)

    return pd.DataFrame(rows)


def run_validation():
    train, test, _ = load_fd001()

    # Construct targets and features.
    train = add_rul_labels(train)
    train = cap_rul(train, RUL_CAP)
    train = add_rolling_features(train)

    baseline_features = ["cycle"] + FEATURES

    rolling_features = [
        col for col in train.columns
        if "_mean_" in col or "_std_" in col
    ]

    feature_sets = {
        "All_Windows": baseline_features + rolling_features,
    }

    test_lengths = test.groupby("unit")["cycle"].max().to_numpy()

    X_groups = train["unit"].to_numpy()
    y = train["RUL"].to_numpy()

    splitter = GroupKFold(n_splits=N_SPLITS)
    results = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(train, y, X_groups), start=1
    ):
        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]

        rng = np.random.default_rng(RANDOM_STATE + fold)

        validation_rows = sample_validation_rows(
            fold_val,
            test_lengths,
            rng,
        )

        if validation_rows.empty:
            continue

        y_val = validation_rows["RUL"].clip(upper=RUL_CAP)

        for feature_name, features in feature_sets.items():
            X_train = fold_train[features]
            y_train = fold_train["RUL"]

            X_val = validation_rows[features]

            for model_name, model in build_models().items():
                model.fit(X_train, y_train)

                predictions = model.predict(X_val)
                predictions = np.clip(predictions, 0, RUL_CAP)

                metrics = evaluate_regression(y_val, predictions)

                results.append({
                    "Fold": fold,
                    "Features": feature_name,
                    "Model": model_name,
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "NASA_Score": metrics["NASA_Score"],
                })

        print(
            f"Fold {fold}/{N_SPLITS} complete | "
            f"Validation observations: {len(validation_rows)}"
        )

    results_df = pd.DataFrame(results)

    summary = (
        results_df
        .groupby(["Features", "Model"])
        .agg(
            MAE_Mean=("MAE", "mean"),
            MAE_Std=("MAE", "std"),
            RMSE_Mean=("RMSE", "mean"),
            RMSE_Std=("RMSE", "std"),
            NASA_Mean=("NASA_Score", "mean"),
            NASA_Std=("NASA_Score", "std"),
        )
        .round(3)
        .sort_values(["MAE_Mean", "NASA_Mean"])
    )

    print("\nFOLD RESULTS")
    print(results_df.round(3).to_string(index=False))

    print("\n5-FOLD SUMMARY")
    print(summary.to_string())

    return results_df, summary


if __name__ == "__main__":
    results, summary = run_validation()
