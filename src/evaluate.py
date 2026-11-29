"""Посчитать бейзлайн и обучить модель.

Бейзлайн — доля опозданий на обучении для связки перевозчик, аэропорт
вылета и час. Если такой связки в обучении не было, берётся более общая.
Модель — градиентный бустинг scikit-learn. На проверке август–сентябрь 2026
сравниваем PR-AUC.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
MODELS = ROOT / "models"

KEYS = ["carrier", "Origin", "dep_hour"]
TEXT = ["carrier"]
CATEGORIES = ["DayOfWeek", "dep_hour", "origin_weather_code", "dest_weather_code"]
NUMBERS = [
    "Distance",
    "baseline_rate",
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
COLUMNS = ["late", "Origin", "Dest", *TEXT, *CATEGORIES, *[c for c in NUMBERS if c != "baseline_rate"]]


def rate_table(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    grouped = frame.groupby(keys, sort=False)["late"].agg(total="sum", count="count")
    grouped = grouped.reset_index()
    grouped["rate"] = (grouped["total"] / grouped["count"]).astype("float32")
    return grouped[keys + ["rate"]]


def lookup(frame: pd.DataFrame, table: pd.DataFrame, keys: list[str]) -> np.ndarray:
    merged = frame[keys].merge(table, on=keys, how="left", sort=False)
    if len(merged) != len(frame):
        raise RuntimeError(f"склейка изменила число строк: {keys}")
    return merged["rate"].to_numpy(dtype="float32")


def fill_missing(primary: np.ndarray, *fallbacks: np.ndarray, default: float) -> np.ndarray:
    filled = primary.astype("float32")
    for fallback in fallbacks:
        missing = np.isnan(filled)
        filled[missing] = fallback[missing]
    filled[np.isnan(filled)] = default
    return filled


def baseline_rate(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    by_hour = rate_table(train, KEYS)
    by_airport = rate_table(train, ["carrier", "Origin"])
    by_carrier = rate_table(train, ["carrier"])
    overall = float(train["late"].mean())

    exact = lookup(test, by_hour, KEYS)
    exact_share = float(np.mean(~np.isnan(exact)))
    test_rate = fill_missing(
        exact,
        lookup(test, by_airport, ["carrier", "Origin"]),
        lookup(test, by_carrier, ["carrier"]),
        default=overall,
    )

    grouped = train.groupby(KEYS, sort=False)["late"].agg(total="sum", count="count").reset_index()
    merged = train[KEYS + ["late"]].merge(grouped, on=KEYS, how="left", sort=False)
    loo = (merged["total"] - merged["late"]) / (merged["count"] - 1)
    loo = loo.where(merged["count"] > 1).to_numpy(dtype="float32")
    train_rate = fill_missing(
        loo,
        lookup(train, by_airport, ["carrier", "Origin"]),
        lookup(train, by_carrier, ["carrier"]),
        default=overall,
    )
    return train_rate, test_rate, exact_share


def matrix(frame: pd.DataFrame, encoder: OrdinalEncoder, fit: bool) -> np.ndarray:
    text = frame[TEXT].astype(str)
    codes = encoder.fit_transform(text) if fit else encoder.transform(text)
    categories = frame[CATEGORIES].to_numpy(dtype="float32")
    numbers = frame[NUMBERS].to_numpy(dtype="float32")
    return np.hstack([codes.astype("float32"), categories, numbers])


def main() -> None:
    print("load", flush=True)
    train = pd.read_parquet(INTERIM / "train.parquet", columns=COLUMNS)
    test = pd.read_parquet(INTERIM / "test.parquet", columns=COLUMNS)
    train_rate, test_rate, exact_share = baseline_rate(train, test)
    train["baseline_rate"] = train_rate
    test["baseline_rate"] = test_rate

    baseline_ap = average_precision_score(test["late"], test_rate)
    print(f"baseline PR-AUC {baseline_ap:.4f} exact {exact_share:.3f}", flush=True)

    encoder = OrdinalEncoder(
        dtype="int32",
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
    )
    x_train = matrix(train, encoder, fit=True)
    y_train = train["late"].to_numpy()
    del train
    print("fit", x_train.shape, flush=True)
    model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=40,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        early_stopping=False,
        class_weight="balanced",
        random_state=0,
        categorical_features=list(range(len(TEXT) + len(CATEGORIES))),
    )
    model.fit(x_train, y_train)
    del x_train, y_train

    scores = model.predict_proba(matrix(test, encoder, fit=False))[:, 1]
    model_ap = average_precision_score(test["late"], scores)
    print(f"model PR-AUC {model_ap:.4f}")
    print(f"delta {model_ap - baseline_ap:.4f}")

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "encoder": encoder, "text": TEXT, "categories": CATEGORIES, "numbers": NUMBERS},
        MODELS / "boosting.joblib",
    )


if __name__ == "__main__":
    main()
