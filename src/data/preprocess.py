
import pandas as pd

SELECTED_SENSORS = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]

# Keep operating settings as a separate experimental feature group.
OPERATING_SETTINGS = ["setting_1", "setting_2"]

FEATURES = SELECTED_SENSORS + OPERATING_SETTINGS


def add_rul_labels(train: pd.DataFrame) -> pd.DataFrame:
    """Generate remaining useful life labels for training engines."""

    data = train.copy()

    max_cycles = data.groupby("unit")["cycle"].transform("max")

    data["RUL"] = max_cycles - data["cycle"]

    return data


def cap_rul(
    data: pd.DataFrame,
    threshold: int = 125,
) -> pd.DataFrame:
    """Apply an upper bound to RUL targets."""

    result = data.copy()
    result["RUL"] = result["RUL"].clip(upper=threshold)

    return result


def prepare_test_data(
    test: pd.DataFrame,
    test_rul: pd.DataFrame,
) -> pd.DataFrame:
    """Extract the last observation of each test engine."""

    last_observations = (
        test.sort_values(["unit", "cycle"])
        .groupby("unit")
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )

    last_observations["RUL"] = test_rul["RUL"].to_numpy()

    return last_observations


def select_features(data: pd.DataFrame) -> pd.DataFrame:
    """Select the initial sensor and operating-setting features."""

    return data[["unit", "cycle"] + FEATURES + ["RUL"]].copy()


def add_rolling_features(data: pd.DataFrame) -> pd.DataFrame:
    result = data.sort_values(["unit", "cycle"]).copy()

    sensor_cols = SELECTED_SENSORS
    grouped = result.groupby("unit")[sensor_cols]

    features = {}

    for window in (5, 10, 20):
        rolling = grouped.rolling(window=window, min_periods=1)

        means = rolling.mean().reset_index(level=0, drop=True)
        stds = rolling.std().fillna(0).reset_index(level=0, drop=True)

        for col in sensor_cols:
            features[f"{col}_mean_{window}"] = means[col]
            features[f"{col}_std_{window}"] = stds[col]

    rolling_features = pd.DataFrame(features, index=result.index)
    return pd.concat([result, rolling_features], axis=1).reset_index(drop=True)