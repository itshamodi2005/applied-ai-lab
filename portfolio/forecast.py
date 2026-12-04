"""Retail demand forecasting with an explicitly synthetic daily series."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def demo_data(days=180, seed=42):
    if days < 60:
        raise ValueError("At least 60 days are required.")
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    demand = np.maximum(0, np.round(80 + 0.35*t + 14*np.sin(2*np.pi*t/7) + rng.normal(0, 5, days)))
    return pd.Series(demand, index=pd.date_range("2025-01-01", periods=days), name="units")


def features(history):
    t = len(history)
    return [t, np.sin(2*np.pi*t/7), np.cos(2*np.pi*t/7),
            history[-1], history[-7], np.mean(history[-7:])]


def fit(history):
    values = np.asarray(history, dtype=float)
    if len(values) < 14:
        raise ValueError("At least 14 historical observations are required.")
    x = [features(values[:i]) for i in range(7, len(values))]
    return Ridge(alpha=1.0).fit(x, values[7:])


def forecast(history, horizon=7):
    if horizon < 1:
        raise ValueError("Horizon must be positive.")
    values = list(np.asarray(history, dtype=float))
    model = fit(values)
    result = []
    for _ in range(horizon):
        prediction = max(0.0, float(model.predict([features(values)])[0]))
        values.append(prediction)
        result.append(prediction)
    return np.array(result)


def backtest(series, holdout=28, horizon=7):
    if horizon < 1 or holdout < horizon or holdout % horizon or len(series)-holdout < 14:
        raise ValueError("Use a positive horizon, a divisible holdout and sufficient training history.")
    rows = []
    for start in range(len(series)-holdout, len(series), horizon):
        history = series.iloc[:start].to_numpy()
        predictions = forecast(history, horizon)
        baseline = np.resize(history[-7:], horizon)
        for offset, (pred, base) in enumerate(zip(predictions, baseline)):
            position = start + offset
            rows.append((series.index[position], float(series.iloc[position]), pred, base))
    return pd.DataFrame(rows, columns=["date", "actual", "ridge", "seasonal_naive"]).set_index("date")


def mae(results):
    return {name: float((results[name]-results["actual"]).abs().mean())
            for name in ("ridge", "seasonal_naive")}
