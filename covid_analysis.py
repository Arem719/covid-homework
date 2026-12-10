"""Окремий варіант аналізу COVID-19: EDA, регресія і класифікація.

Файл covid_data.csv має лежати поруч зі скриптом, або передай шлях через --data.
Запуск: python covid_analysis.py --sample 15000 --no-show
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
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
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")

RANDOM_STATE = 42
HIGH_CASES_THRESHOLD = 1000
PLOTS_DIR = Path("plots")
SHOW_PLOTS = True


def save_plot(name):
    """Кладе поточний графік у папку plots."""
    PLOTS_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def resolve_data(path):
    """Шукає файл із даними, щоб працювало і без --data."""
    candidates = [
        Path(path),
        Path("covid_data.csv"),
        Path("owid-covid-data.csv"),
        Path("data/covid_data.csv"),
        Path("data/owid-covid-data.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "covid_data.csv not found. Put the OWID CSV next to this script "
        "or pass --data path/to/covid_data.csv"
    )


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def run_eda(df):
    """Огляд даних: пропуски, статистика і графіки."""
    print("1. Огляд даних")

    print("\nПерші 5 рядків:")
    print(df.head(5))
    print("\nІнформація про таблицю:")
    df.info()
    print("\nКолонки:")
    print(df.columns.tolist())

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\nПропуски (топ-20):")
    print(missing.head(20))
    print(f"\nДублікатів: {df.duplicated().sum():,}")

    key_cols = [
        "total_cases",
        "new_cases",
        "total_deaths",
        "new_deaths",
        "total_vaccinations",
    ]
    existing = [c for c in key_cols if c in df.columns]
    if existing:
        print("\nСтатистика по головних колонках:")
        print(df[existing].describe())
        print("\nМедіани:")
        print(df[existing].median())

    if "date" not in df.columns:
        print("\nНемає колонки date, графіки за датою пропускаємо.")
        return df

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # випадки і смерті в Україні
    ua = df[df["location"].eq("Ukraine")].sort_values("date")
    if not ua.empty and {"total_cases", "total_deaths"}.issubset(ua.columns):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        axes[0].plot(ua["date"], ua["total_cases"], color="#2563eb")
        axes[0].set_title("Total COVID-19 cases — Ukraine")
        axes[0].set_xlabel("Date")
        axes[0].set_ylabel("Total cases")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(ua["date"], ua["total_deaths"], color="#f97316")
        axes[1].set_title("Total COVID-19 deaths — Ukraine")
        axes[1].set_xlabel("Date")
        axes[1].set_ylabel("Total deaths")
        axes[1].grid(True, alpha=0.3)

        save_plot("01_ukraine_cases_deaths")
    else:
        print("Рядків України немає, графік пропущено.")

    # дати максимуму і мінімуму для трьох країн
    print("\nНайбільші і найменші значення new_cases/new_deaths:")
    for country in ["United States", "Ukraine", "Germany"]:
        c_data = df[df["location"].eq(country)].dropna(subset=["date"])
        if c_data.empty:
            continue
        parts = []
        for col, label in [("new_cases", "new_cases"), ("new_deaths", "new_deaths")]:
            if col not in c_data.columns or c_data[col].isna().all():
                continue
            max_row = c_data.loc[c_data[col].idxmax()]
            min_row = c_data.loc[c_data[col].idxmin()]
            parts.append(
                f"  {label}: max {max_row['date']:%Y-%m-%d} "
                f"({max_row[col]:,.0f}), min {min_row['date']:%Y-%m-%d} "
                f"({min_row[col]:,.0f})"
            )
        if parts:
            print(f"\n{country}:")
            print("\n".join(parts))

    # останній доступний день по кожній країні
    latest = df.dropna(subset=["date"]).sort_values("date")
    latest = latest.groupby("location", as_index=False).tail(1)
    if "continent" in latest.columns:
        latest = latest[latest["continent"].notna()]

    # топ-10 за загальною кількістю випадків
    if "total_cases" in latest.columns and not latest.empty:
        top10 = latest.nlargest(10, "total_cases").sort_values("total_cases")
        plt.figure(figsize=(10, 6))
        sns.barplot(data=top10, x="total_cases", y="location", color="#2dd4bf")
        plt.title("Top 10 countries by total COVID-19 cases (latest date)")
        plt.xlabel("Total cases")
        plt.ylabel("")
        save_plot("02_top10_total_cases")

    # смерті на мільйон по континентах, по одному рядку на країну,
    # інакше всі дні підряд зіпсують графік
    if "total_deaths_per_million" not in latest.columns:
        if {"total_deaths", "population"}.issubset(latest.columns):
            latest["total_deaths_per_million"] = (
                latest["total_deaths"] / latest["population"] * 1_000_000
            )
    box_df = latest.dropna(subset=["total_deaths_per_million"])
    if "continent" in box_df.columns and not box_df.empty:
        box_df = box_df[box_df["continent"].notna()]
        plt.figure(figsize=(12, 6))
        sns.boxplot(
            data=box_df,
            x="continent",
            y="total_deaths_per_million",
            color="#60a5fa",
        )
        plt.title("COVID-19 deaths per million by continent (latest values)")
        plt.xlabel("")
        plt.ylabel("Deaths per million")
        plt.xticks(rotation=30, ha="right")
        save_plot("03_deaths_per_million_by_continent")

    # кореляції ключових показників
    corr_candidates = [
        "new_cases_per_million",
        "new_deaths_per_million",
        "total_vaccinations_per_hundred",
        "stringency_index",
        "reproduction_rate",
        "gdp_per_capita",
        "population_density",
        "life_expectancy",
    ]
    corr_cols = [c for c in corr_candidates if c in df.columns]
    if len(corr_cols) >= 3:
        plt.figure(figsize=(9, 7))
        sns.heatmap(
            df[corr_cols].corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
        )
        plt.title("Correlation of key COVID-19 indicators")
        save_plot("04_correlation_heatmap")

    return df


def prepare_ml(df, sample_size):
    """Готує таблицю ознак і дві цілі для навчання."""
    ml = df.copy()

    if "new_cases" not in ml.columns:
        raise ValueError("The dataset must contain a 'new_cases' column.")

    ml["new_cases"] = pd.to_numeric(ml["new_cases"], errors="coerce")
    # на початку пандемії вакцинації ще не було, ставимо 0
    if "total_vaccinations" not in ml.columns:
        ml["total_vaccinations"] = 0
    ml["total_vaccinations"] = pd.to_numeric(
        ml["total_vaccinations"], errors="coerce"
    ).fillna(0)

    ml["high_cases"] = (ml["new_cases"] > HIGH_CASES_THRESHOLD).astype(int)
    ml = ml.dropna(subset=["new_cases"]).copy()

    if "continent" in ml.columns:
        # у OWID є агрегати (World, континенти) без continent, їх прибираємо
        before = len(ml)
        ml = ml[ml["continent"].notna()].copy()
        dropped = before - len(ml)
        if dropped:
            print(f"Прибрано {dropped:,} агрегатів без континенту.")
        ml["continent"] = ml["continent"].fillna("Unknown")
    else:
        ml["continent"] = "Unknown"
    ml = pd.get_dummies(ml, columns=["continent"], drop_first=True, dtype=int)

    if "iso_code" in ml.columns:
        ml["iso_code"] = LabelEncoder().fit_transform(ml["iso_code"].astype(str))

    # колонки, обчислені з new_cases, дають витік цілі, вони нам не потрібні
    leaky = [
        c
        for c in ml.columns
        if c.startswith("new_cases_") or c.startswith("total_cases")
    ]

    drop_cols = ["new_cases", "high_cases", "date", "location", *leaky]
    features = ml.drop(columns=[c for c in drop_cols if c in ml.columns])
    features = features.select_dtypes(include=[np.number])

    # константні колонки нічого не пояснюють
    features = features.loc[:, features.nunique(dropna=False) > 1]
    features = features.fillna(features.median(numeric_only=True)).fillna(0)

    y_reg = ml["new_cases"].astype(float)
    y_clf = ml["high_cases"].astype(int)

    # для швидкості беремо випадкові N рядків, 0 означає всі
    if sample_size and len(features) > sample_size:
        picked = features.sample(n=sample_size, random_state=RANDOM_STATE).index
        features = features.loc[picked]
        y_reg = y_reg.loc[picked]
        y_clf = y_clf.loc[picked]

    print("\n2. Дані для ML")
    print(f"Рядків: {len(features):,}")
    print(f"Ознак: {features.shape[1]}")
    print("\nБаланс класів (high_cases):")
    print(y_clf.value_counts(normalize=True).round(3))
    print("\nНазви ознак:")
    print(features.columns.tolist())

    if y_clf.nunique() < 2:
        raise ValueError("high_cases has only one class; adjust the threshold.")

    return features, y_reg, y_clf


def run_regression(X, y):
    """Порівнює кілька регресій на нових випадках."""
    print("\n3. Регресія: new_cases")

    # спочатку ділимо, масштабування навчаємо тільки на train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=1)": Ridge(alpha=1.0),
        "Lasso (alpha=0.1)": Lasso(alpha=0.1, max_iter=5000),
    }

    results = {}
    for name, model in models.items():
        # sklearn повертає від'ємний RMSE, тому мінусуємо
        cv = cross_val_score(
            model,
            X_train_s,
            y_train,
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        results[name] = {
            "RMSE": rmse(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "R2": r2_score(y_test, pred),
            "CV RMSE": float(-cv.mean()),
        }

    # поліном другого ступеня, він гнучкіший і легко перенавчається
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_s)
    X_test_poly = poly.transform(X_test_s)
    poly_model = LinearRegression()
    poly_model.fit(X_train_poly, y_train)
    poly_pred = poly_model.predict(X_test_poly)
    results["Polynomial (deg=2)"] = {
        "RMSE": rmse(y_test, poly_pred),
        "MAE": mean_absolute_error(y_test, poly_pred),
        "R2": r2_score(y_test, poly_pred),
        "CV RMSE": np.nan,
    }

    # підбір alpha для Ridge
    ridge_grid = GridSearchCV(
        Ridge(),
        {"alpha": np.logspace(-3, 3, 7)},
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_grid.fit(X_train_s, y_train)
    best_ridge = ridge_grid.best_estimator_
    ridge_pred = best_ridge.predict(X_test_s)
    results["Ridge (tuned)"] = {
        "RMSE": rmse(y_test, ridge_pred),
        "MAE": mean_absolute_error(y_test, ridge_pred),
        "R2": r2_score(y_test, ridge_pred),
        "CV RMSE": float(-ridge_grid.best_score_),
    }
    print(f"Найкращий alpha для Ridge: {ridge_grid.best_params_['alpha']:.4g}")

    reg_table = pd.DataFrame(results).T.sort_values("RMSE")
    print("\nРезультати регресії:")
    print(reg_table.round(3))

    # кращу модель малюємо на графіку факт проти прогнозу
    best_name = reg_table.index[0]
    best_model = best_ridge if best_name == "Ridge (tuned)" else models.get(best_name)
    if best_model is None and best_name == "Polynomial (deg=2)":
        best_pred = poly_pred
    else:
        best_pred = best_model.predict(X_test_s)

    # точки мають лягти на діагональ y = x
    plot_idx = np.random.default_rng(RANDOM_STATE).choice(
        len(y_test), size=min(2500, len(y_test)), replace=False
    )
    plt.figure(figsize=(8, 6))
    plt.scatter(
        np.asarray(y_test)[plot_idx],
        np.asarray(best_pred)[plot_idx],
        s=12,
        alpha=0.35,
        color="#2563eb",
    )
    upper = max(float(np.max(y_test)), float(np.max(best_pred)))
    plt.plot([0, upper], [0, upper], "r--", linewidth=1.2)
    plt.title(f"Actual vs predicted new cases — {best_name}")
    plt.xlabel("Actual new cases")
    plt.ylabel("Predicted new cases")
    save_plot("05_regression_actual_vs_predicted")

    # хто менший RMSE, той кращий
    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=reg_table.reset_index(),
        x="RMSE",
        y="index",
        color="#2dd4bf",
    )
    plt.title("Regression models: test RMSE (lower is better)")
    plt.xlabel("RMSE")
    plt.ylabel("")
    save_plot("06_regression_rmse_comparison")

    return reg_table, best_name


def run_classification(X, y):
    """Порівнює класифікатори для дня з більш ніж 1000 випадків."""
    print(f"\n4. Класифікація: high_cases (new_cases > {HIGH_CASES_THRESHOLD})")

    # stratify зберігає пропорцію класів у train і test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # лишаємо 15 найсильніших ознак, fit тільки на train
    k = min(15, X_train_s.shape[1])
    selector = SelectKBest(f_classif, k=k).fit(X_train_s, y_train)
    X_train_sel = selector.transform(X_train_s)
    X_test_sel = selector.transform(X_test_s)
    selected_names = X.columns[selector.get_support()].tolist()
    print(f"SelectKBest лишив {k} ознак:")
    print(selected_names)

    # SMOTE досинтезує приклади рідкого класу, робимо це тільки для train
    print("\nДо SMOTE:", dict(zip(*np.unique(y_train, return_counts=True))))
    minority = int(y_train.value_counts().min())
    if minority >= 6:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train_res, y_train_res = smote.fit_resample(X_train_sel, y_train)
    else:
        print("Рідкісний клас замалий для SMOTE, лишаємо train як є.")
        X_train_res, y_train_res = X_train_sel, y_train
    print("Після SMOTE: ", dict(zip(*np.unique(y_train_res, return_counts=True))))

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        # навчаємо на збалансованому train, перевіряємо на оригінальному test
        model.fit(X_train_res, y_train_res)
        pred = model.predict(X_test_sel)
        results[name] = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
        }
        fitted[name] = model

    # випадковий перебір параметрів для Random Forest, метрика F1
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        param_distributions=param_dist,
        n_iter=8,
        cv=3,
        scoring="f1",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_search.fit(X_train_res, y_train_res)
    tuned_rf = rf_search.best_estimator_
    tuned_pred = tuned_rf.predict(X_test_sel)
    results["Random Forest (tuned)"] = {
        "Accuracy": accuracy_score(y_test, tuned_pred),
        "Precision": precision_score(y_test, tuned_pred, zero_division=0),
        "Recall": recall_score(y_test, tuned_pred, zero_division=0),
        "F1": f1_score(y_test, tuned_pred, zero_division=0),
    }
    fitted["Random Forest (tuned)"] = tuned_rf
    print(f"Найкращі параметри RF: {rf_search.best_params_}")

    clf_table = pd.DataFrame(results).T.sort_values("F1", ascending=False)
    print("\nРезультати класифікації:")
    print(clf_table.round(3))

    # матриця помилок для найкращої моделі
    best_name = clf_table.index[0]
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test_sel)

    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"≤ {HIGH_CASES_THRESHOLD}", f"> {HIGH_CASES_THRESHOLD}"],
        yticklabels=[f"≤ {HIGH_CASES_THRESHOLD}", f"> {HIGH_CASES_THRESHOLD}"],
    )
    plt.title(f"Confusion matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_plot("07_classification_confusion_matrix")

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=clf_table.reset_index(),
        x="F1",
        y="index",
        color="#f59e0b",
    )
    plt.title("Classification models: test F1 (higher is better)")
    plt.xlabel("F1 score")
    plt.ylabel("")
    save_plot("08_classification_f1_comparison")

    # важливість ознак: у дерев є feature_importances_, у лінійних коефіцієнти
    if hasattr(best_model, "feature_importances_"):
        importance = np.asarray(best_model.feature_importances_)
        source = "feature importance"
    elif hasattr(best_model, "coef_"):
        importance = np.abs(np.asarray(best_model.coef_).ravel())
        source = "|coefficient|"
    else:
        importance = np.asarray(selector.scores_)[selector.get_support()]
        source = "SelectKBest score"

    imp = pd.DataFrame({"feature": selected_names, "value": importance})
    imp = imp.sort_values("value", ascending=False).head(15)
    plt.figure(figsize=(9, 6))
    sns.barplot(data=imp, x="value", y="feature", color="#a78bfa")
    plt.title(f"Top features — {best_name} ({source})")
    plt.xlabel(source)
    plt.ylabel("")
    save_plot("09_feature_importance")

    print(f"\nНайкращий класифікатор: {best_name}")
    print(f"F1 = {clf_table.loc[best_name, 'F1']:.3f}")

    return clf_table, best_name


def main():
    global SHOW_PLOTS

    parser = argparse.ArgumentParser(description="COVID-19 аналіз і ML")
    parser.add_argument(
        "--data",
        default="covid_data.csv",
        help="шлях до CSV від Our World in Data",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=15_000,
        help="максимум рядків для ML (0 = усі)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="зберігати графіки без відкриття вікон",
    )
    args = parser.parse_args()

    SHOW_PLOTS = not args.no_show
    data_path = resolve_data(args.data)
    print(f"Читаємо: {data_path.resolve()}")
    df = pd.read_csv(data_path, low_memory=False)
    print(f"Рядків: {len(df):,} | Колонок: {df.shape[1]}")

    # спочатку EDA, він повертає таблицю з розпарсеною датою
    df = run_eda(df)
    features, y_reg, y_clf = prepare_ml(df, args.sample)

    reg_table, best_reg = run_regression(features, y_reg)
    clf_table, best_clf = run_classification(features, y_clf)

    print("\n5. Підсумок")
    print(f"Краща регресія: {best_reg}")
    print(f"Кращий класифікатор: {best_clf}")
    print(f"Графіки: {PLOTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
