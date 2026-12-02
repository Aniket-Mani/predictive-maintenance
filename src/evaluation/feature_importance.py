
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

from src.data.load_data import load_fd001
from src.data.preprocess import add_rul_labels, cap_rul, FEATURES


def analyze_feature_importance():
    train, _, _ = load_fd001()
    train = add_rul_labels(train)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, val_idx = next(
        splitter.split(train, groups=train["unit"])
    )

    train_data = train.iloc[train_idx]
    val_data = train.iloc[val_idx]

    feature_cols = ["cycle"] + FEATURES

    X_train = train_data[feature_cols]
    X_val = val_data[feature_cols]

    y_train = cap_rul(train_data)["RUL"]
    y_val = cap_rul(val_data)["RUL"]

    model = XGBRegressor(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    importance = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=42,
        n_jobs=1,
    )

    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance.importances_mean,
        "std": importance.importances_std,
    }).sort_values("importance", ascending=False)

    print("\nFEATURE IMPORTANCE")
    print(importance_df.to_string(index=False))

    plt.figure(figsize=(11, 7))

    plt.barh(
        importance_df["feature"],
        importance_df["importance"],
        xerr=importance_df["std"],
    )

    plt.gca().invert_yaxis()
    plt.xlabel("Increase in validation MAE after permutation")
    plt.title("XGBoost Permutation Feature Importance")
    plt.tight_layout()
    plt.show()

    return importance_df


if __name__ == "__main__":
    analyze_feature_importance()
