"""Forecast national transplant and donor volumes, with a proper backtest.

Usage:
    python forecast.py      # needs historical_transplants.csv / historical_donors.csv from etl_historical.py

Models compared
    naive        next year = this year (the baseline every model must beat)
    drift        straight line from the first to the last observed year
    holt         Holt's exponential smoothing with a damped trend (statsmodels)
    ridge_lags   ridge regression on the last 3 years and a time index (scikit-learn)

Backtest
    Rolling-origin evaluation: for each year from 2010 to 2024, train only on
    earlier years and predict that year. This is how the model would have done
    in real life. Scores: MAE (average miss, in transplants or donors) and MAPE
    (average miss in percent).

Forecast
    The best model by MAPE forecasts 2025 to 2027. The 80% range comes from the
    model's own backtest errors, widened for each extra year ahead.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from etl_historical import historical_donors, historical_transplants, national_series

ROOT = Path(__file__).parent
SERIES = {
    "transplants": "Organ transplants",
    "deceased_donors": "Deceased donors",
    "living_donors": "Living donors",
}
BACKTEST_YEARS = range(2010, 2025)
HORIZON = 3
LAGS = 3


# ----------------------------------------------------------------- models
def naive(y: pd.Series, h: int) -> np.ndarray:
    return np.repeat(float(y.iloc[-1]), h)


def drift(y: pd.Series, h: int) -> np.ndarray:
    slope = (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
    return float(y.iloc[-1]) + slope * np.arange(1, h + 1)


def holt(y: pd.Series, h: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            y.to_numpy(float), trend="add", damped_trend=True
        ).fit()
    return fit.forecast(h)


def ridge_lags(y: pd.Series, h: int, alpha: float = 1.0) -> np.ndarray:
    values = list(y.to_numpy(float))
    X, target = [], []
    for i in range(LAGS, len(values)):
        X.append([*values[i - LAGS : i], i])
        target.append(values[i])
    model = Ridge(alpha=alpha).fit(np.array(X), np.array(target))
    preds = []
    for step in range(h):  # predict one year, feed it back in, repeat
        i = len(values)
        nxt = float(model.predict(np.array([[*values[i - LAGS : i], i]]))[0])
        preds.append(nxt)
        values.append(nxt)
    return np.array(preds)


MODELS = {"naive": naive, "drift": drift, "holt": holt, "ridge_lags": ridge_lags}


# --------------------------------------------------------------- backtest
def backtest(y: pd.Series, years=BACKTEST_YEARS) -> pd.DataFrame:
    rows = []
    for year in years:
        train = y[y.index < year]
        if year not in y.index or len(train) < LAGS + 5:
            continue
        actual = float(y.loc[year])
        for name, model in MODELS.items():
            pred = float(model(train, 1)[0])
            rows.append(
                {
                    "year": year,
                    "model": name,
                    "actual": actual,
                    "pred": pred,
                    "error": pred - actual,
                }
            )
    return pd.DataFrame(rows)


def score(bt: pd.DataFrame) -> pd.DataFrame:
    bt = bt.assign(abs_err=bt.error.abs(), pct_err=100 * bt.error.abs() / bt.actual)
    return (
        bt.groupby("model")
        .agg(MAE=("abs_err", "mean"), MAPE=("pct_err", "mean"))
        .round(1)
        .sort_values("MAPE")
    )


def forecast(
    y: pd.Series, bt: pd.DataFrame, best: str, h: int = HORIZON, level: float = 0.80
) -> pd.DataFrame:
    point = MODELS[best](y, h)
    errors = bt.loc[bt.model == best, "error"].abs()
    q = float(np.quantile(errors, level))
    years = np.arange(y.index.max() + 1, y.index.max() + 1 + h)
    width = q * np.sqrt(np.arange(1, h + 1))  # uncertainty grows with the horizon
    return pd.DataFrame(
        {
            "year": years,
            "forecast": point.round(0),
            "low": (point - width).round(0),
            "high": (point + width).round(0),
        }
    )


# ------------------------------------------------------------------ chart
def plot(history: pd.DataFrame, forecasts: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = [
        ("transplants", ["transplants"]),
        ("donors", ["deceased_donors", "living_donors"]),
    ]
    colors = {
        "transplants": "#c0392b",
        "deceased_donors": "#2c3e50",
        "living_donors": "#27ae60",
    }
    for ax, (title, cols) in zip(axes, panels):
        for col in cols:
            y = history[col].dropna()
            ax.plot(y.index, y.values, color=colors[col], lw=2, label=SERIES[col])
            f = forecasts[col]
            ax.plot(
                [y.index[-1], *f.year],
                [y.iloc[-1], *f.forecast],
                color=colors[col],
                lw=2,
                ls="--",
            )
            ax.fill_between(f.year, f.low, f.high, color=colors[col], alpha=0.15, lw=0)
        ax.axvspan(2019.6, 2020.4, color="#f1c40f", alpha=0.25, lw=0)
        ax.text(
            2020, ax.get_ylim()[1] * 0.97, "COVID", ha="center", va="top", fontsize=8
        )
        ax.set_title(
            f"{'Transplants' if title == 'transplants' else 'Organ donors'} in Canada, with 2025 to 2027 forecast"
        )
        ax.legend(frameon=False, loc="upper left")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.text(
        0.01,
        0.01,
        "Dashed line and shaded band: forecast with 80% range. Source: CIHI CanODT, 1988 to 2024.",
        fontsize=8,
        color="#7f8c8d",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    history = national_series(historical_transplants(), historical_donors())
    history.to_csv(ROOT / "national_series.csv")
    scores_all, forecasts, chosen = [], {}, {}
    for col, label in SERIES.items():
        y = history[col].dropna().astype(float)
        bt = backtest(y)
        sc = score(bt)
        best = sc.index[0]
        chosen[col] = best
        forecasts[col] = forecast(y, bt, best)
        scores_all.append(sc.assign(series=col).reset_index())
        print(
            f"\n{label} ({int(y.index.min())} to {int(y.index.max())}): backtest {min(BACKTEST_YEARS)} to 2024"
        )
        print(sc.to_string())
        print(f"Best: {best}. Forecast:\n{forecasts[col].to_string(index=False)}")
    pd.concat(scores_all).to_csv(ROOT / "backtest_scores.csv", index=False)
    pd.concat(
        [f.assign(series=c, model=chosen[c]) for c, f in forecasts.items()]
    ).to_csv(ROOT / "national_forecast.csv", index=False)
    plot(history, forecasts, ROOT / "chart_national_forecast.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
