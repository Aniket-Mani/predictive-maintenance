
from pathlib import Path

import pandas as pd



PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

COLUMN_NAMES = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_fd001(data_dir: str | Path = DATA_DIR):
    """Load NASA C-MAPSS FD001 training, test and RUL datasets."""

    data_dir = Path(data_dir)

    train_path = data_dir / "train_FD001.txt"
    test_path = data_dir / "test_FD001.txt"
    rul_path = data_dir / "RUL_FD001.txt"

    for path in (train_path, test_path, rul_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

    train = pd.read_csv(
        train_path,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
    )

    test = pd.read_csv(
        test_path,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
    )

    rul = pd.read_csv(
        rul_path,
        sep=r"\s+",
        header=None,
        names=["RUL"],
    )

    # Basic data integrity checks
    if train.shape[1] != 26 or test.shape[1] != 26:
        raise ValueError("Unexpected number of columns.")

    if train.isnull().values.any() or test.isnull().values.any():
        raise ValueError("Missing values found in sensor data.")

    if rul.shape[0] != test["unit"].nunique():
        raise ValueError("Test RUL count does not match engine count.")

    return train, test, rul


def print_dataset_summary(train, test, rul):
    print("\n========== DATASET SUMMARY ==========")

    print(f"Training shape: {train.shape}")
    print(f"Testing shape:  {test.shape}")
    print(f"RUL shape:      {rul.shape}")

    print(f"\nTraining engines: {train['unit'].nunique()}")
    print(f"Testing engines:  {test['unit'].nunique()}")

    print(
        f"\nTraining cycles: "
        f"{train['cycle'].min()} - {train['cycle'].max()}"
    )

    print(
        f"Test cycles: "
        f"{test['cycle'].min()} - {test['cycle'].max()}"
    )

    print("\nTraining sample:")
    print(train.head())

    print("\nRUL sample:")
    print(rul.head())


if __name__ == "__main__":
    train, test, rul = load_fd001()
    print_dataset_summary(train, test, rul)
