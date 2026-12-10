"""Прогноз нових випадків на 7 днів уперед.

Ціль — new_cases_smoothed_per_million через 7 днів, ознаки — те саме
зараз і тиждень тому. Щоб train не бачив майбутнього, оцінюємо
на часових фолдах TimeSeriesSplit.
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

CSV_PATH = "covid_data.csv"
CASE_RATE = "new_cases_smoothed_per_million"
HORIZON = timedelta(days=7)
KEYS = ["iso_code", "date"]

FEATURES = [
    CASE_RATE,
    "new_deaths_smoothed_per_million",
    "population_density",
    "median_age",
    "cases_7_days_ago",
]


def load_forecast_data():
    """Читає CSV і робить таблицю, де ціль — значення через 7 днів."""
    columns = [
        *KEYS,
        "continent",
        CASE_RATE,
        "new_deaths_smoothed_per_million",
        "population_density",
        "median_age",
    ]
    data = pd.read_csv(Path(__file__).parent / CSV_PATH, usecols=columns)
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="coerce")
    data = data.dropna(subset=[*KEYS, "continent", CASE_RATE]).drop_duplicates()

    if data.duplicated(KEYS).any():
        raise ValueError("Conflicting data for the same country and date")

    data = data.drop(columns="continent")

    # для дати D ціль — значення в D + 7 днів
    rates = data[[*KEYS, CASE_RATE]]
    future = rates.assign(date=rates["date"] + HORIZON).rename(
        columns={CASE_RATE: "target"}
    )
    # а в рядку D + 7 попереднє значення — це те, що було в D
    previous = rates.assign(date=rates["date"] + HORIZON).rename(
        columns={CASE_RATE: "cases_7_days_ago"}
    )

    data = data.merge(right=future, on=KEYS, validate="one_to_one")
    data = data.merge(right=previous, on=KEYS, how="left", validate="one_to_one")
    return data.sort_values(by=["date", "iso_code"], ignore_index=True)


def temporal_folds(issue_dates, n_splits=5):
    """Індекси train/validation так, щоб train не бачив майбутнього."""
    unique_dates = pd.DatetimeIndex(issue_dates.unique()).sort_values()
    splitter = TimeSeriesSplit(n_splits=n_splits)

    for train_days, validation_days in splitter.split(unique_dates):
        first_validation = unique_dates[validation_days[0]]
        # ціль рядка D це D + 7, тому train обмежуємо цією датою
        train_cutoff = first_validation - HORIZON
        train_mask = issue_dates < train_cutoff
        val_mask = issue_dates.isin(unique_dates[validation_days])
        yield np.flatnonzero(train_mask), np.flatnonzero(val_mask)


def make_model():
    return HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=31,
        random_state=42,
    )


def evaluate(data):
    """Метрики на кожному часовому фолді."""
    data = data.dropna(subset=["target"]).reset_index(drop=True)
    X = data[FEATURES]
    y = data["target"]

    rows = []
    for fold, (train_idx, val_idx) in enumerate(temporal_folds(data["date"]), 1):
        print(
            f"  Fold {fold}: train={len(train_idx)}, val={len(val_idx)} ...", flush=True
        )
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[val_idx])

        rows.append(
            {
                "fold": fold,
                "train_rows": len(train_idx),
                "val_rows": len(val_idx),
                "mae": mean_absolute_error(y.iloc[val_idx], pred),
                "rmse": np.sqrt(mean_squared_error(y.iloc[val_idx], pred)),
                "r2": r2_score(y.iloc[val_idx], pred),
            }
        )

    return pd.DataFrame(rows)


def fit_final_model(data):
    """Навчає фінальну модель на всіх рядках з ціллю."""
    train = data.dropna(subset=["target"])
    model = make_model()
    model.fit(train[FEATURES], train["target"])
    return model


def forecast_latest(data, model):
    """Прогноз для останньої доступної дати кожної країни."""
    latest = data.sort_values("date").groupby("iso_code", as_index=False).tail(1).copy()
    latest["prediction"] = model.predict(latest[FEATURES])
    latest["forecast_date"] = latest["date"] + HORIZON
    return latest[["iso_code", "date", "forecast_date", "prediction"]].sort_values(
        "prediction", ascending=False, ignore_index=True
    )


def main():
    print("--- Завантаження даних ---")
    data = load_forecast_data()
    print("Рядків:", len(data), "| Країн:", data["iso_code"].nunique())
    print(data.head())

    print("\n--- Оцінка на часових фолдах ---")
    scores = evaluate(data)
    print(scores.to_string(index=False))
    print("\nСередні метрики:")
    print(scores[["mae", "rmse", "r2"]].mean().to_string())

    print("\n--- Фінальна модель і прогноз ---")
    model = fit_final_model(data)
    forecast = forecast_latest(data, model)
    print(forecast.head(20).to_string(index=False))
    forecast.to_csv(Path(__file__).parent / "covid_forecast_7d.csv", index=False)
    print("\nПрогноз збережено у 'covid_forecast_7d.csv'")


if __name__ == "__main__":
    main()
