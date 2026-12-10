"""
Evaluation protocol for the demand forecasting tasks (Task 7, reused unchanged in Tasks 8-10).

Setting: day-ahead forecast made at 00:00 UTC of day D for the 24 hours of day D.
A forecaster is a function  forecaster(history) -> 24 values,
where `history` is the demand series up to and including 23:00 of day D-1.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "251057" / "251057_training.csv"

# ---- Split dates (UTC, inclusive) ----
TRAIN_START, TRAIN_END = "2013-07-01 00:00", "2014-05-31 23:00"
VAL_START, VAL_END = "2014-06-01 00:00", "2014-06-23 23:00"
TEST_START, TEST_END = "2014-06-24 00:00", "2014-06-30 23:00"   # last week: 7 daily walk-forward folds

HORIZON = 24  # hours forecast per fold


def load_demand(path=DATA_FILE):
    """Hourly demand in kWh, cleaned the same way as in Part 6:
    5 zero hours (meter outage, 2014-03-03) and the missing timestamp are filled by time interpolation."""
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp").sort_index().asfreq("h")
    demand = df["Demand"].mask(df["Demand"] == 0).interpolate(method="time")
    demand.name = "demand"
    return demand


def fold_days(start, end):
    """List of the days (00:00 UTC) that are forecast, one fold per day."""
    return list(pd.date_range(start, end, freq="D", tz="UTC").normalize().unique())


def mae(actual, forecast):
    return float(np.mean(np.abs(np.asarray(forecast) - np.asarray(actual))))


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((np.asarray(forecast) - np.asarray(actual)) ** 2)))


def nrmse(actual, forecast):
    """RMSE normalised by the MEAN of the actual values in the same evaluation window."""
    return rmse(actual, forecast) / float(np.mean(actual))


def walk_forward(y, forecaster, days):
    """Expanding-window walk-forward: for every day D, give the forecaster all data before 00:00 of D,
    and compare its 24 forecasts with the actual demand of day D.
    Returns a DataFrame with timestamp, fold, actual and forecast."""
    rows = []
    for day in days:
        history = y.loc[: day - pd.Timedelta(hours=1)]
        actual = y.loc[day: day + pd.Timedelta(hours=HORIZON - 1)]
        forecast = np.asarray(forecaster(history), dtype=float)
        assert len(forecast) == HORIZON, "a forecaster must return 24 values"
        rows.append(pd.DataFrame({"fold": day.strftime("%Y-%m-%d"), "actual": actual.values,
                                  "forecast": forecast}, index=actual.index))
    return pd.concat(rows)


def score(predictions):
    """Scores for the whole window (all folds pooled) plus the mean and worst of the daily folds."""
    per_fold = predictions.groupby("fold").apply(
        lambda f: pd.Series({"MAE": mae(f["actual"], f["forecast"]), "nRMSE": nrmse(f["actual"], f["forecast"])}))
    return {
        "MAE": mae(predictions["actual"], predictions["forecast"]),
        "RMSE": rmse(predictions["actual"], predictions["forecast"]),
        "nRMSE": nrmse(predictions["actual"], predictions["forecast"]),
        "nRMSE_fold_mean": per_fold["nRMSE"].mean(),
        "nRMSE_fold_worst": per_fold["nRMSE"].max(),
    }
