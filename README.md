
# Aircraft Engine Predictive Maintenance

Predictive maintenance system that estimates the Remaining Useful Life (RUL) of aircraft engines using multivariate sensor data and XGBoost.

The project uses the NASA C-MAPSS FD001 turbofan engine dataset and provides a Streamlit interface for uploading sensor data and generating RUL predictions.

## Features

- C-MAPSS FD001 data loading and preprocessing
- Engine-wise RUL target generation
- RUL target capping at 125 cycles
- Sensor feature selection
- Rolling-window statistical feature engineering
- XGBoost regression model
- GroupKFold cross-validation by engine
- MAE, RMSE and NASA scoring evaluation
- Saved model inference without retraining
- Streamlit dashboard for CSV uploads and predictions
- Downloadable prediction results

## Model Performance

**Final model:** XGBoost Regressor

| Metric | FD001 Test Result |
|---|---:|
| Test engines | 100 |
| Features | 101 |
| MAE | 12.934 |
| RMSE | 17.485 |
| NASA Score | 522.466 |

The model was trained using the complete FD001 training dataset and evaluated against the official FD001 test labels.

## Feature Engineering

The model uses:

- Engine cycle
- 14 selected sensor measurements
- 2 operating settings
- Rolling means over 5, 10 and 20 cycles
- Rolling standard deviations over 5, 10 and 20 cycles

Total: 101 input features.

Rolling statistics are calculated independently for each engine using its available historical observations.

## Tech Stack

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Matplotlib
- Seaborn

## Project Structure

```text
predictive-maintenance/
│
├── data/
│   └── raw/
│       ├── train_FD001.txt
│       ├── test_FD001.txt
│       └── RUL_FD001.txt
│
├── models/
│   └── xgb_fd001.json
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── src/
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── feature_importance.py
│   │   ├── feature_ablation.py
│   │   ├── truncated_validation.py
│   │   └── robust_validation.py
│   │
│   ├── models/
│   │   └── train.py
│   │
│   └── predictive_maintenance/
│       ├── predict.py
│       ├── inference.py
│       └── app.py
│
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd predictive-maintenance
```

Install dependencies:

```bash
uv sync
```

Ensure the FD001 dataset files are placed inside:

```text
data/raw/
```

## Train and Evaluate

Train the final XGBoost model and evaluate it on the official FD001 test set:

```bash
uv run python -m src.predictive_maintenance.predict
```

The trained model is saved to:

```text
models/xgb_fd001.json
```

## Run Inference

Load the saved model and generate predictions without retraining:

```bash
uv run python -m src.predictive_maintenance.inference
```

## Run the Dashboard

Start the Streamlit application:

```bash
uv run streamlit run src/predictive_maintenance/app.py
```

Upload a CSV containing engine sensor readings.

The dashboard provides:

- Predicted RUL for each engine
- Critical, Warning and Healthy status categories
- Engine-level prediction results
- CSV export of predictions

## Evaluation Metrics

**Mean Absolute Error (MAE)**

Measures the average absolute difference between predicted and actual RUL.

**Root Mean Squared Error (RMSE)**

Penalizes larger prediction errors more heavily.

**NASA Scoring Function**

Uses an asymmetric penalty that penalizes RUL overestimation more heavily than underestimation.

## Limitations

- The current implementation uses the FD001 operating condition.
- The model's training target is capped at 125 cycles.
- Predictions are limited to a maximum of 125 cycles.
- The model has not been validated on FD002, FD003 or FD004.
- The dashboard is a local application, not a deployed production service.
- Maintenance status thresholds are illustrative and should not be treated as certified aviation maintenance decisions.

## Future Improvements

- Evaluate the model on additional C-MAPSS subsets.
- Explore temporal deep learning models.
- Improve generalization across operating conditions.
- Add prediction uncertainty estimates.
- Extend the dashboard with engine-level degradation visualizations.

## License

Add your chosen open-source license here.
