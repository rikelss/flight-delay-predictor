"""Обучить LightGBM и сравнить его с логистической регрессией.

Категории передаются как есть: перевозчик, аэропорты, день, час, код погоды.
Параметры подбираются по июлю 2026, итог считается на августе–сентябре.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluate import baseline_rate

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
MODELS = ROOT / "models"

CATEGORIES = [
    "carrier",
    "Origin",
    "Dest",
    "DayOfWeek",
    "dep_hour",
    "origin_weather_code",
    "dest_weather_code",
]
NUMBERS = [
    "Distance",
    "origin_late_n",
    "origin_late_rate",
    "dest_late_n",
    "dest_late_rate",
    "route_late_n",
    "route_late_rate",
    "origin_temp_c",
    "origin_precip_mm",
    "origin_wind_kmh",
    "origin_gust_kmh",
    "origin_cloud_pct",
    "dest_temp_c",
    "dest_precip_mm",
    "dest_wind_kmh",
    "dest_gust_kmh",
    "dest_cloud_pct",
]
FEATURES = CATEGORIES + NUMBERS
LABELS = {
    "carrier": "перевозчик",
    "Origin": "аэропорт вылета",
    "Dest": "аэропорт прилёта",
    "DayOfWeek": "день недели",
    "dep_hour": "час вылета",
    "Distance": "расстояние",
    "origin_late_n": "сколько рейсов уже вылетело",
    "origin_late_rate": "доля опозданий в вылете",
    "dest_late_n": "сколько рейсов уже прилетало",
    "dest_late_rate": "доля опозданий в прилёте",
    "route_late_n": "сколько раз уже летали маршрутом",
    "route_late_rate": "доля опозданий маршрута",
    "origin_temp_c": "температура в вылете",
    "origin_precip_mm": "осадки в вылете",
    "origin_wind_kmh": "ветер в вылете",
    "origin_gust_kmh": "порывы в вылете",
    "origin_cloud_pct": "облачность в вылете",
    "origin_weather_code": "код погоды в вылете",
    "dest_temp_c": "температура в прилёте",
    "dest_precip_mm": "осадки в прилёте",
    "dest_wind_kmh": "ветер в прилёте",
    "dest_gust_kmh": "порывы в прилёте",
    "dest_cloud_pct": "облачность в прилёте",
    "dest_weather_code": "код погоды в прилёте",
}
CONFIGS = [
    {"num_leaves": 31, "learning_rate": 0.1},
    {"num_leaves": 63, "learning_rate": 0.05},
    {"num_leaves": 127, "learning_rate": 0.05},
]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["late", "FlightDate", *FEATURES]
    train = pd.read_parquet(INTERIM / "train.parquet", columns=columns)
    test = pd.read_parquet(INTERIM / "test.parquet", columns=columns)
    for column in CATEGORIES:
        levels = pd.Index(train[column].dropna().unique())
        train[column] = pd.Categorical(train[column], categories=levels)
        test[column] = pd.Categorical(test[column], categories=levels)
    return train, test


def scores(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    return (
        float(average_precision_score(y_true, y_score)),
        float(roc_auc_score(y_true, y_score)),
    )


def fit_lightgbm(train: pd.DataFrame, test: pd.DataFrame) -> lgb.LGBMClassifier:
    cutoff = pd.Timestamp("2026-07-01")
    earlier = train["FlightDate"] < cutoff
    x_fit = train.loc[earlier, FEATURES]
    y_fit = train.loc[earlier, "late"]
    x_valid = train.loc[~earlier, FEATURES]
    y_valid = train.loc[~earlier, "late"]
    print(f"search fit {len(x_fit)} valid {len(x_valid)}", flush=True)

    best = None
    for config in CONFIGS:
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=300,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=0,
            n_jobs=-1,
            verbose=-1,
            **config,
        )
        model.fit(
            x_fit,
            y_fit,
            eval_set=[(x_valid, y_valid)],
            eval_metric="average_precision",
            categorical_feature=CATEGORIES,
            callbacks=[lgb.early_stopping(40), lgb.log_evaluation(0)],
        )
        valid_ap, valid_auc = scores(y_valid, model.predict_proba(x_valid)[:, 1])
        print(
            f"leaves {config['num_leaves']} lr {config['learning_rate']} "
            f"trees {model.best_iteration_} valid PR-AUC {valid_ap:.4f} ROC-AUC {valid_auc:.4f}",
            flush=True,
        )
        if best is None or valid_ap > best[0]:
            best = (valid_ap, config, model.best_iteration_)

    valid_ap, config, trees = best
    print(f"chosen leaves {config['num_leaves']} lr {config['learning_rate']} trees {trees}", flush=True)
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=trees,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=0,
        n_jobs=-1,
        verbose=-1,
        **config,
    )
    model.fit(train[FEATURES], train["late"], categorical_feature=CATEGORIES)
    test_ap, test_auc = scores(test["late"], model.predict_proba(test[FEATURES])[:, 1])
    print(f"lightgbm PR-AUC {test_ap:.4f} ROC-AUC {test_auc:.4f}", flush=True)
    return model, test_ap


def save_importance(model: lgb.LGBMClassifier) -> None:
    gain = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(gain)[-12:]
    names = [LABELS[FEATURES[i]] for i in order]
    plt.figure(figsize=(8, 5))
    plt.barh(names, gain[order], color="#3d6f8a")
    plt.xlabel("вклад в разбиения")
    plt.title("Что модель считает важным")
    plt.tight_layout()
    MODELS.mkdir(parents=True, exist_ok=True)
    plt.savefig(MODELS / "feature_importance.png", dpi=140)
    plt.close()
    top = np.argsort(gain)[::-1][:8]
    for index in top:
        print(f"importance {LABELS[FEATURES[index]]} {gain[index]:.0f}")


def fit_logistic(train: pd.DataFrame, test: pd.DataFrame) -> None:
    print("logistic", flush=True)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype="float32")
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler(with_mean=False)
    x_train = sparse.hstack(
        [
            encoder.fit_transform(train[CATEGORIES].astype(str)),
            sparse.csr_matrix(scaler.fit_transform(imputer.fit_transform(train[NUMBERS])).astype("float32")),
        ]
    ).tocsr()
    y_train = train["late"].to_numpy()
    model = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=12, tol=1e-3, random_state=0)
    model.fit(x_train, y_train)
    del x_train
    x_test = sparse.hstack(
        [
            encoder.transform(test[CATEGORIES].astype(str)),
            sparse.csr_matrix(scaler.transform(imputer.transform(test[NUMBERS])).astype("float32")),
        ]
    ).tocsr()
    probability = model.predict_proba(x_test)[:, 1]
    pr_auc, roc_auc = scores(test["late"], probability)
    print(f"logistic PR-AUC {pr_auc:.4f} ROC-AUC {roc_auc:.4f}")
    joblib.dump({"model": model, "encoder": encoder, "imputer": imputer, "scaler": scaler}, MODELS / "logistic.joblib")


def main() -> None:
    print("load", flush=True)
    train, test = load()
    _, test_rate, exact_share = baseline_rate(train, test)
    pr_auc, roc_auc = scores(test["late"], test_rate)
    print(f"baseline PR-AUC {pr_auc:.4f} ROC-AUC {roc_auc:.4f} exact {exact_share:.3f}", flush=True)

    model, light_ap = fit_lightgbm(train, test)
    print(f"lightgbm minus baseline {light_ap - pr_auc:.4f}", flush=True)
    save_importance(model)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "categories": CATEGORIES}, MODELS / "lightgbm.joblib")
    fit_logistic(train, test)


if __name__ == "__main__":
    main()
