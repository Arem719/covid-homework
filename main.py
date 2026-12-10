"""Аналіз даних про COVID-19: графіки, регресія і класифікація."""

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RANDOM_STATE = 42
HIGH_CASES_THRESHOLD = 1000
LAG_DAYS = 7
DEFAULT_SAMPLE = 30_000
BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"
RESULTS_PATH = BASE_DIR / "results.json"

# характеристики країни і політики, вони не залежать від сьогоднішніх випадків
BASE_FEATURES = [
    "population_density",
    "median_age",
    "aged_65_older",
    "gdp_per_capita",
    "life_expectancy",
    "human_development_index",
    "stringency_index",
    "log_population",
]

# показники того самого дня: для чесного прогнозу їх краще брати із запізненням
SAME_DAY_FEATURES = [
    "new_deaths",
    "new_deaths_per_million",
    "new_tests_per_thousand",
    "positive_rate",
    "icu_patients_per_million",
    "hosp_patients_per_million",
    "new_vaccinations_smoothed_per_million",
]

# ці колонки беремо тиждень тому, щоб модель не бачила сьогоднішню відповідь
LAG_COLUMNS = [
    "new_cases_smoothed_per_million",
    "new_deaths_smoothed_per_million",
    "reproduction_rate",
    "positive_rate",
    "new_tests_per_thousand",
    "new_vaccinations_smoothed_per_million",
    "icu_patients_per_million",
    "hosp_patients_per_million",
]

# лаги самої цілі, вони найсильніше впливають на new_cases
CASE_LAG_COLUMNS = ["new_cases", "new_cases_smoothed"]
CASE_LAGS = [1, 7, 14]


def load_data(path):
    """Читає CSV від Our World in Data і лишає тільки країни."""
    path = Path(path)
    if not path.is_absolute():
        path = BASE_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"Не знайдено файл: {path.resolve()}")

    df = pd.read_csv(path, low_memory=False)
    required = {"location", "date", "new_cases"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"У CSV немає обов'язкових колонок: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "location"]).copy()

    # в OWID є агрегати на кшталт World, вони без continent і нам не потрібні
    if "continent" in df.columns:
        df = df[df["continent"].notna()].copy()
    if "iso_code" in df.columns:
        df = df[df["iso_code"].notna()].copy()

    df = df.drop_duplicates(subset=["location", "date"], keep="last")
    df = df.sort_values(["location", "date"]).reset_index(drop=True)

    df["new_cases"] = (
        pd.to_numeric(df["new_cases"], errors="coerce").fillna(0).clip(lower=0)
    )
    if "new_deaths" in df.columns:
        df["new_deaths"] = (
            pd.to_numeric(df["new_deaths"], errors="coerce").fillna(0).clip(lower=0)
        )

    print(f"Завантажено {len(df):,} рядків, країн: {df['location'].nunique():,}")
    print(f"Період: {df['date'].min().date()} — {df['date'].max().date()}")
    return df


def add_features(df):
    """Робить ціль для класифікації і лаговані ознаки."""
    df = df.copy()
    df["high_cases"] = (df["new_cases"] > HIGH_CASES_THRESHOLD).astype(int)

    if "population" in df.columns:
        df["log_population"] = np.log1p(
            pd.to_numeric(df["population"], errors="coerce").clip(lower=0)
        )

    for col in LAG_COLUMNS:
        if col in df.columns:
            df[f"{col}_lag{LAG_DAYS}"] = df.groupby("location")[col].shift(LAG_DAYS)

    for lag in CASE_LAGS:
        for col in CASE_LAG_COLUMNS:
            if col in df.columns:
                df[f"{col}_lag{lag}"] = df.groupby("location")[col].shift(lag)

    return df


def get_features(df):
    """Повертає список ознак, які є в таблиці."""
    lag_features = [
        f"{col}_lag{LAG_DAYS}" for col in LAG_COLUMNS if f"{col}_lag{LAG_DAYS}" in df
    ]
    case_lag_features = [
        f"{col}_lag{lag}"
        for lag in CASE_LAGS
        for col in CASE_LAG_COLUMNS
        if f"{col}_lag{lag}" in df
    ]
    same_day_features = [col for col in SAME_DAY_FEATURES if col in df.columns]
    features = (
        [col for col in BASE_FEATURES if col in df.columns]
        + same_day_features
        + case_lag_features
        + lag_features
    )
    # прибираємо дублікати, порядок лишаємо як є
    features = list(dict.fromkeys(features))
    if not features:
        raise ValueError("Не знайдено жодної ознаки для ML")
    return features


def save_plot(fig, name, show=False):
    """Зберігає графік у папку plots."""
    PLOTS_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    out = PLOTS_DIR / f"{name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out


def run_eda(df, show=False):
    """Кілька графіків для огляду даних."""
    # випадки і смерті в Україні
    ua = df[df["location"] == "Ukraine"].sort_values("date")
    if not ua.empty:
        fig, ax1 = plt.subplots(figsize=(12, 5))
        ax1.plot(
            ua["date"], ua["new_cases"], color="#2563eb", lw=1.5, label="Нові випадки"
        )
        ax1.set_ylabel("Нові випадки", color="#2563eb")
        ax1.tick_params(axis="y", labelcolor="#2563eb")
        if "new_deaths" in ua.columns:
            ax2 = ax1.twinx()
            ax2.plot(
                ua["date"],
                ua["new_deaths"],
                color="#dc2626",
                lw=1.2,
                alpha=0.8,
                label="Нові смерті",
            )
            ax2.set_ylabel("Нові смерті", color="#dc2626")
            ax2.tick_params(axis="y", labelcolor="#dc2626")
        ax1.set_title("COVID-19 в Україні: нові випадки та смерті")
        ax1.set_xlabel("Дата")
        save_plot(fig, "01_ukraine_cases_deaths", show=show)

    # топ-10 країн за останньою датою
    latest = df.sort_values("date").groupby("location", as_index=False).tail(1)
    value_col = "total_cases" if "total_cases" in latest.columns else "new_cases"
    top10 = latest.nlargest(10, value_col).sort_values(value_col)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top10, x=value_col, y="location", ax=ax, color="#2dd4bf")
    ax.set_title(f"Топ-10 країн за {value_col} (остання дата)")
    ax.set_xlabel(value_col)
    ax.set_ylabel("")
    save_plot(fig, "02_top10_latest", show=show)

    # кореляції між числовими ознаками, для швидкості на вибірці
    corr_cols = [
        col
        for col in [
            "new_cases",
            "new_deaths",
            "population_density",
            "median_age",
            "gdp_per_capita",
            "stringency_index",
            *[f"{c}_lag{LAG_DAYS}" for c in LAG_COLUMNS],
        ]
        if col in df.columns
    ]
    corr_data = df[corr_cols].dropna(how="all")
    if len(corr_data) > 20_000:
        corr_data = corr_data.sample(20_000, random_state=RANDOM_STATE)
    corr = corr_data.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, annot=False, cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Кореляційна матриця числових ознак")
    save_plot(fig, "03_correlation_heatmap", show=show)

    # випадків дуже багато, тому дивимося на логарифм
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(np.log1p(df["new_cases"]), bins=60, ax=ax, color="#8b5cf6")
    ax.set_title("Розподіл log(1 + new_cases)")
    ax.set_xlabel("log(1 + new_cases)")
    save_plot(fig, "04_log_new_cases", show=show)


def prepare_ml(df, features, sample_size=DEFAULT_SAMPLE):
    """Відбирає рядки і ділить дані на навчальні й тестові."""
    ml = df.dropna(subset=["new_cases", "high_cases"]).copy()

    # рядки без лагів нам не підходять
    lag_features = [col for col in features if "_lag" in col]
    if lag_features:
        ml = ml.dropna(subset=lag_features, how="all").copy()

    if sample_size and len(ml) > sample_size:
        ml = ml.sample(sample_size, random_state=RANDOM_STATE).copy()
    if len(ml) < 100:
        raise ValueError(f"Залишилось замало рядків для ML: {len(ml)}")

    X = ml[features]
    y_reg = ml["new_cases"]
    y_clf = ml["high_cases"]

    if y_clf.nunique() < 2:
        raise ValueError("У цілі high_cases лише один клас — зміни поріг.")

    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X, y_reg, test_size=0.2, random_state=RANDOM_STATE
    )
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X,
        y_clf,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_clf,
    )

    print(f"Рядків для ML: {len(ml):,}, ознак: {len(features)}")
    print(f"Класи high_cases: {dict(y_clf.value_counts().sort_index())}")
    return {
        "X_train_reg": X_train_reg,
        "X_test_reg": X_test_reg,
        "y_train_reg": y_train_reg,
        "y_test_reg": y_test_reg,
        "X_train_clf": X_train_clf,
        "X_test_clf": X_test_clf,
        "y_train_clf": y_train_clf,
        "y_test_clf": y_test_clf,
    }


def run_regression(X_train, X_test, y_train, y_test, show=False):
    """Навчає три регресії і повертає таблицю метрик і найкращу модель."""
    # для лінійних моделей: заповнення пропусків і масштабування
    linear_prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    # для дерев масштабування не потрібне
    tree_prep = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    # ціль логарифмуємо, бо випадків дуже багато і розкид великий
    models = {
        "Ridge": Pipeline([("prep", linear_prep), ("model", Ridge(alpha=1.0))]),
        "Random Forest": TransformedTargetRegressor(
            regressor=Pipeline(
                [
                    ("prep", tree_prep),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=150,
                            max_depth=20,
                            min_samples_leaf=2,
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "HistGradientBoosting": TransformedTargetRegressor(
            regressor=Pipeline(
                [
                    ("prep", tree_prep),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            learning_rate=0.05,
                            max_iter=250,
                            max_leaf_nodes=31,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }

    # підбираємо alpha для Ridge на крос-валідації, тест не бере участі
    ridge_grid = GridSearchCV(
        models["Ridge"],
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_grid.fit(X_train, y_train)
    models["Ridge"] = ridge_grid.best_estimator_

    rows = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append(
            {
                "model": name,
                "mse": mean_squared_error(y_test, pred),
                "rmse": np.sqrt(mean_squared_error(y_test, pred)),
                "mae": mean_absolute_error(y_test, pred),
                "r2": r2_score(y_test, pred),
                "cv_r2": cross_val_score(
                    model, X_train, y_train, cv=3, scoring="r2", n_jobs=-1
                ).mean(),
            }
        )

    results = pd.DataFrame(rows).sort_values("r2", ascending=False)
    best_name = str(results.iloc[0]["model"])
    best_model = models[best_name]

    print("\nРегресія (new_cases):")
    print(results.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"Найкраща: {best_name}, R2 = {results.iloc[0]['r2']:.3f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, predictions[best_name], alpha=0.35, s=18, color="#0f766e")
    lo = min(float(y_test.min()), float(predictions[best_name].min()))
    hi = max(float(y_test.max()), float(predictions[best_name].max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5)
    ax.set_xlabel("Фактичні new_cases")
    ax.set_ylabel("Прогноз")
    ax.set_title(f"Predicted vs Actual: {best_name}")
    save_plot(fig, "05_regression_actual_vs_predicted", show=show)

    return {
        "table": results,
        "best_name": best_name,
        "best_model": best_model,
        "predictions": predictions,
    }


def run_classification(X_train, X_test, y_train, y_test, show=False):
    """Навчає класифікатори для класу high_cases."""
    linear_prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    tree_prep = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    # класи нерівні, тому даємо їм ваги замість SMOTE
    models = {
        "Logistic Regression": Pipeline(
            [
                ("prep", linear_prep),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", tree_prep),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=20,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", tree_prep),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=250,
                        max_leaf_nodes=31,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    rows = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
                "false_negatives": int(
                    confusion_matrix(y_test, pred, labels=[0, 1])[1, 0]
                ),
                "cv_f1": cross_val_score(
                    model, X_train, y_train, cv=3, scoring="f1", n_jobs=-1
                ).mean(),
            }
        )

    results = pd.DataFrame(rows).sort_values("f1", ascending=False)
    best_name = str(results.iloc[0]["model"])
    best_model = models[best_name]

    print("\nКласифікація (high_cases):")
    print(results.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"Найкращий: {best_name}, F1 = {results.iloc[0]['f1']:.3f}")

    cm = confusion_matrix(y_test, predictions[best_name], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["<1000", ">=1000"],
        yticklabels=["<1000", ">=1000"],
        ax=ax,
    )
    ax.set_title(f"Confusion matrix: {best_name}")
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Фактично")
    save_plot(fig, "06_classification_confusion_matrix", show=show)

    return {
        "table": results,
        "best_name": best_name,
        "best_model": best_model,
        "predictions": predictions,
    }


def run_feature_importance(model, X_test, y_test, show=False):
    """Дивиться, як псується F1, коли значення ознаки перемішати."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scoring="f1",
    )
    importance = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("importance", ascending=False)

    top = importance.head(10).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance"], color="#f59e0b")
    ax.set_title("Топ-10 ознак (permutation importance, F1)")
    ax.set_xlabel("Зміна F1")
    save_plot(fig, "07_feature_importance", show=show)
    return importance


def main(data_path="covid_data.csv", sample_size=DEFAULT_SAMPLE, show=False):
    if not show:
        plt.switch_backend("Agg")

    print("COVID-19: огляд даних і ML\n")

    df = load_data(data_path)
    df = add_features(df)
    features = get_features(df)

    run_eda(df, show=show)

    prepared = prepare_ml(df, features, sample_size=sample_size)
    reg = run_regression(
        prepared["X_train_reg"],
        prepared["X_test_reg"],
        prepared["y_train_reg"],
        prepared["y_test_reg"],
        show=show,
    )
    clf = run_classification(
        prepared["X_train_clf"],
        prepared["X_test_clf"],
        prepared["y_train_clf"],
        prepared["y_test_clf"],
        show=show,
    )

    print("\nВажливість ознак:")
    importance = run_feature_importance(
        clf["best_model"],
        prepared["X_test_clf"],
        prepared["y_test_clf"],
        show=show,
    )
    print(importance.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    def to_json(value):
        # numpy і Path не вміють писатися в json самі
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        return value

    summary = {
        "rows_total": int(len(df)),
        "countries": int(df["location"].nunique()),
        "ml_rows": int(len(prepared["X_train_reg"]) + len(prepared["X_test_reg"])),
        "features": features,
        "best_regression": reg["best_name"],
        "regression_metrics": reg["table"].to_dict(orient="records"),
        "best_classification": clf["best_name"],
        "classification_metrics": clf["table"].to_dict(orient="records"),
        "top_features": importance.head(10).to_dict(orient="records"),
        "plots_dir": str(PLOTS_DIR.resolve()),
    }
    RESULTS_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=to_json),
        encoding="utf-8",
    )

    print(f"\nГрафіки: {PLOTS_DIR.resolve()}")
    print(f"Метрики: {RESULTS_PATH.resolve()}")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="COVID-19 аналіз і ML")
    parser.add_argument(
        "--data",
        default="covid_data.csv",
        help="шлях до CSV від Our World in Data",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=DEFAULT_SAMPLE,
        help=f"скільки рядків брати для ML (0 = усі), зараз {DEFAULT_SAMPLE}",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="відкривати графіки у вікнах",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(data_path=args.data, sample_size=args.sample, show=args.show)
