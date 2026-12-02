
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # Positive error means predicted RUL is too high.
    error = np.asarray(y_pred) - np.asarray(y_true)

    score = np.where(
        error < 0,
        np.exp(-error / 13) - 1,
        np.exp(error / 10) - 1,
    ).sum()

    return {
        "MAE": mae,
        "RMSE": rmse,
        "NASA_Score": score,
    }
