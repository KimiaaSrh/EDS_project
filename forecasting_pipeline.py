"""
Reproducible forecasting pipeline: cleaning -> features -> models -> rolling day-ahead forecast.
Built in Task 10, reused in Task 11.

Setting (same as Tasks 7-9): at 00:00 UTC of day D, forecast the 24 hourly demand values of day D
(24 h horizon, 0 h lead time). After the day has passed, its actual demand is added to the history
and the next day is forecast (rolling origin).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "251057"
TRAINING_FILE = DATA_DIR / "251057_training.csv"
FORECAST_FILE = DATA_DIR / "251057_forecast.csv"

SEED = 42
HORIZON = 24

# Best GBT configuration selected on validation in Task 9
GBT_PARAMS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)

WEATHER_COLUMNS = {
    "Temperature": "temperature",
    "Cloud_cover (%)": "cloud_cover",
    "Wind_speed_10m (km/h)": "wind_speed",
    "direct_radiation (W/m²)": "direct_rad",
    "diffuse_radiation (W/m²)": "diffuse_rad",
}


# ---------------------------------------------------------------- 1. data + cleaning
def load_data(files=(TRAINING_FILE, FORECAST_FILE)):
    """Read the CSV files, put them on one regular hourly time axis and clean demand and weather.
    Cleaning (from Tasks 5-6): missing timestamps become NaN rows; demand = 0 (meter outage) -> NaN;
    gaps are filled by time interpolation."""
    parts = [pd.read_csv(f, parse_dates=["timestamp"], index_col="timestamp") for f in files]
    raw = pd.concat(parts).sort_index()
    raw = raw[~raw.index.duplicated(keep="first")].asfreq("h")

    data = raw[["Demand"] + list(WEATHER_COLUMNS)].rename(columns={"Demand": "demand", **WEATHER_COLUMNS})
    data["demand"] = data["demand"].mask(data["demand"] == 0)
    data = data.interpolate(method="time")
    return data


# ---------------------------------------------------------------- 2. features
def build_features(data):
    """Features known at 00:00 of the forecast day (same as Task 9). Lags are on log demand."""
    log_y = np.log(data["demand"])
    day = data.index.normalize()
    radiation = data["direct_rad"] + data["diffuse_rad"]

    f = pd.DataFrame(index=data.index)
    f["lag_24h"] = log_y.shift(24)
    f["lag_48h"] = log_y.shift(48)
    f["lag_168h"] = log_y.shift(168)
    f["prev_day_mean"] = log_y.shift(24).rolling(24).mean()
    f["last_obs"] = log_y.shift(1).where(data.index.hour == 0).groupby(day).transform("first")
    f["hour"] = data.index.hour
    f["day_of_week"] = data.index.dayofweek
    f["is_weekend"] = (data.index.dayofweek >= 5).astype(int)
    f["month"] = data.index.month
    f["temperature"] = data["temperature"]
    f["heating_degree"] = np.maximum(18 - data["temperature"], 0)
    f["total_radiation"] = radiation
    f["is_dark"] = (radiation == 0).astype(int)
    f["cloud_cover"] = data["cloud_cover"]
    f["wind_speed"] = data["wind_speed"]
    f["temp_daily_mean"] = data["temperature"].groupby(day).transform("mean")
    return f


def hour_dummies(index):
    """23 dummy columns for the hour of day (hour 0 = reference), used by the ARX model."""
    hours = pd.Categorical(index.hour, categories=range(24))
    return pd.get_dummies(hours, prefix="hour", drop_first=True).astype(float).set_index(index)


# ---------------------------------------------------------------- 3. models
# Every model has  fit(data, cutoff)  and  forecast(data, cutoff) -> DataFrame(forecast[, lower, upper])
# where cutoff = 23:00 of the day before the forecast day.

class Baseline:
    """The Task 7 baselines."""
    def __init__(self, kind):
        self.kind = kind

    def fit(self, data, cutoff):
        return self

    def forecast(self, data, cutoff):
        h = data["demand"].loc[:cutoff]
        if self.kind == "naive":
            values = np.repeat(h.iloc[-1], HORIZON)
        elif self.kind == "seasonal_naive_24":
            values = h.iloc[-24:].values
        elif self.kind == "seasonal_naive_168":
            values = h.iloc[-168:-144].values
        elif self.kind == "moving_average_24":
            values = np.repeat(h.iloc[-24:].mean(), HORIZON)
        elif self.kind == "seasonal_moving_average_7d":
            values = h.iloc[-168:].values.reshape(7, 24).mean(axis=0)
        elif self.kind == "drift":
            slope = (h.iloc[-1] - h.iloc[0]) / (len(h) - 1)
            values = h.iloc[-1] + slope * np.arange(1, HORIZON + 1)
        else:
            raise ValueError(self.kind)
        return pd.DataFrame({"forecast": values}, index=_next_day(cutoff))


class StatisticalModel:
    """SARIMA / ARX on log demand (Task 8). Parameters are estimated once in fit();
    forecast() runs the model over all data up to the cutoff (no re-estimation) and
    forecasts the next 24 hours RECURSIVELY (state-space k-step forecast), with prediction intervals.
    smearing=True multiplies the point forecast by mean(exp(training residuals)) (correction found in Task 9);
    the interval bounds are quantiles and are not changed by it."""
    def __init__(self, order, seasonal_order=(0, 0, 0, 0), trend=None, use_hour=False, interval=0.80, smearing=False):
        self.spec = dict(order=order, seasonal_order=seasonal_order, trend=trend)
        self.use_hour = use_hour
        self.alpha = 1 - interval
        self.smearing = smearing
        self.result = None
        self.factor = 1.0

    def _exog(self, index):
        return hour_dummies(index) if self.use_hour else None

    def fit(self, data, cutoff):
        if self.result is None:   # estimate only once (on the training data)
            log_y = np.log(data["demand"].loc[:cutoff])
            self.result = SARIMAX(log_y, exog=self._exog(log_y.index), **self.spec).fit(disp=False)
            if self.smearing:
                self.factor = float(np.mean(np.exp(self.result.resid.iloc[48:])))   # skip start-up hours
        return self

    def forecast(self, data, cutoff):
        log_y = np.log(data["demand"].loc[:cutoff])
        future = _next_day(cutoff)
        updated = self.result.apply(log_y, exog=self._exog(log_y.index))
        fc = updated.get_forecast(HORIZON, exog=self._exog(future))
        interval = np.asarray(fc.conf_int(alpha=self.alpha))
        return pd.DataFrame({
            "forecast": np.exp(np.asarray(fc.predicted_mean)) * self.factor,   # exp = median; factor -> mean
            "lower": np.exp(interval[:, 0]),
            "upper": np.exp(interval[:, 1]),
            "log_sd": np.asarray(fc.se_mean),
        }, index=future)


class GBTModel:
    """Gradient-boosted trees (Task 9): log target + smearing correction, all features.
    Re-trained every day on all hours up to the cutoff. DIRECT strategy: every hour of the day is predicted
    from features known at 00:00, the model never uses its own predictions.
    Also fits two quantile models (10 % and 90 %) for an 80 % prediction interval."""
    def __init__(self, features, params=GBT_PARAMS, interval=0.80):
        self.features = features
        self.params = params
        self.quantiles = ((1 - interval) / 2, 1 - (1 - interval) / 2)

    def fit(self, data, cutoff):
        rows = (self.features.index <= cutoff) & self.features.notna().all(axis=1)
        X, log_y = self.features.loc[rows], np.log(data["demand"].loc[rows[rows].index])
        self.model = HistGradientBoostingRegressor(random_state=SEED, **self.params).fit(X, log_y)
        self.smearing = np.mean(np.exp(log_y - self.model.predict(X)))
        self.quantile_models = [
            HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=SEED, **self.params).fit(X, log_y)
            for q in self.quantiles]
        return self

    def forecast(self, data, cutoff):
        X_next = self.features.loc[_next_day(cutoff)]
        return pd.DataFrame({
            "forecast": np.exp(self.model.predict(X_next)) * self.smearing,
            "lower": np.exp(self.quantile_models[0].predict(X_next)),
            "upper": np.exp(self.quantile_models[1].predict(X_next)),
        }, index=X_next.index)


# ---------------------------------------------------------------- 4. rolling forecast
def _next_day(cutoff):
    return pd.date_range(cutoff + pd.Timedelta(hours=1), periods=HORIZON, freq="h")


def rolling_forecast(models, data, first_day, n_days):
    """Day-by-day out-of-sample forecast. For each day: fit (models decide whether they re-train),
    forecast 24 h from 00:00, then move on; the actual demand of the day is then part of the history.
    Returns one long DataFrame: timestamp, day, h (1..24), model, actual, forecast, [lower, upper]."""
    out = []
    days = pd.date_range(first_day, periods=n_days, freq="D", tz="UTC")
    for day in days:
        cutoff = day - pd.Timedelta(hours=1)
        for name, model in models.items():
            fc = model.fit(data, cutoff).forecast(data, cutoff)
            fc["model"] = name
            fc["day"] = day.strftime("%Y-%m-%d")
            fc["h"] = np.arange(1, HORIZON + 1)
            fc["actual"] = data["demand"].reindex(fc.index).values
            out.append(fc)
    result = pd.concat(out)
    result.index.name = "timestamp"
    return result.reset_index()


# ---------------------------------------------------------------- 5. metrics (same as Task 7)
def mae(actual, forecast):
    return float(np.mean(np.abs(np.asarray(forecast) - np.asarray(actual))))


def rmse(actual, forecast):
    return float(np.sqrt(np.mean((np.asarray(forecast) - np.asarray(actual)) ** 2)))


def nrmse(actual, forecast):
    """RMSE / mean(actual) over the same window (Task 7 definition)."""
    return rmse(actual, forecast) / float(np.mean(actual))
