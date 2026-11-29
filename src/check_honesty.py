"""Проверить, что модель не подглядывает в рейс после вылета.

Смотрим список признаков, историю опозданий, калибровку вероятностей
и тот же прогноз без погоды. Погода в таблице архивная, не прогноз.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from train_lightgbm import CATEGORIES, FEATURES, load

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FLIGHTS = ROOT / "data" / "interim" / "flights"
WEATHER = [
    "origin_weather_code",
    "dest_weather_code",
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
FORBIDDEN = {
    "DepDelay",
    "DepDelayMinutes",
    "ArrDelay",
    "ArrDelayMinutes",
    "DepTime",
    "ArrTime",
    "TaxiOut",
    "TaxiIn",
    "WheelsOff",
    "WheelsOn",
    "AirTime",
    "ActualElapsedTime",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
}


def check_columns(train: pd.DataFrame) -> None:
    present = FORBIDDEN & set(train.columns) & set(FEATURES)
    print("features", len(FEATURES))
    print("forbidden in table", sorted(present) if present else "none")
    print("table columns", list(train.columns))


def check_history() -> None:
    columns = ["FlightDate", "dep_hour", "Origin", "late", "origin_late_n", "origin_late_rate"]
    parts = [
        pd.read_parquet(path, columns=["FlightDate", "dep_hour", "Origin", "late"], filters=[("Origin", "==", "ATL")])
        for path in sorted(FLIGHTS.glob("*.parquet"))
    ]
    raw = pd.concat(parts, ignore_index=True).sort_values(["FlightDate", "dep_hour"], kind="mergesort")
    stored = pd.read_parquet(ROOT / "data" / "interim" / "train.parquet", columns=columns, filters=[("Origin", "==", "ATL")])
    test = pd.read_parquet(ROOT / "data" / "interim" / "test.parquet", columns=columns, filters=[("Origin", "==", "ATL")])
    saved = pd.concat([stored, test], ignore_index=True)
    past_n = raw.groupby("Origin", sort=False)["late"].cumcount()
    past_sum = raw.groupby("Origin", sort=False)["late"].cumsum() - raw["late"]
    rate = past_sum / past_n.where(past_n > 0)
    same_n = np.array_equal(past_n.to_numpy(), saved["origin_late_n"].to_numpy())
    same_rate = np.allclose(rate.fillna(-1), saved["origin_late_rate"].fillna(-1), equal_nan=False)
    print(f"history ATL rows {len(raw)} count matches {same_n} rate matches {same_rate}")


def calibration(y_true: np.ndarray, probability: np.ndarray) -> None:
    edges = np.linspace(0, 1, 11)
    bucket = np.digitize(probability, edges[1:-1])
    print("bin pred actual n")
    gap = 0.0
    for index in range(10):
        mask = bucket == index
        count = int(mask.sum())
        if count == 0:
            continue
        pred = float(probability[mask].mean())
        actual = float(y_true[mask].mean())
        gap += abs(pred - actual) * count
        print(f"{edges[index]:.1f}-{edges[index + 1]:.1f} {pred:.3f} {actual:.3f} {count}")
    print(f"calibration gap {gap / len(y_true):.4f}")

    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1)
    centers, actuals = [], []
    for index in range(10):
        mask = bucket == index
        if mask.sum() == 0:
            continue
        centers.append(probability[mask].mean())
        actuals.append(y_true[mask].mean())
    plt.plot(centers, actuals, marker="o", color="#3d6f8a")
    plt.xlabel("модель сказала")
    plt.ylabel("столько рейсов опоздало")
    plt.title("Сходится ли вероятность с фактом")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(MODELS / "calibration.png", dpi=140)
    plt.close()


def mistakes(frame: pd.DataFrame, probability: np.ndarray) -> None:
    frame = frame[["dep_hour", "carrier", "late"]].copy()
    frame["p"] = probability
    sure_late = frame[frame["p"] >= 0.5]
    missed = frame[(frame["p"] < 0.15) & (frame["late"] == 1)]
    print(
        f"said >=50% n={len(sure_late)} actual {sure_late['late'].mean():.3f}"
    )
    print(f"missed while p<15% n={len(missed)} of lates {len(missed) / frame['late'].sum():.3f}")
    by_hour = frame.groupby("dep_hour").agg(pred=("p", "mean"), actual=("late", "mean"), n=("late", "size"))
    by_hour["gap"] = by_hour["pred"] - by_hour["actual"]
    print("hour pred actual gap")
    for hour, row in by_hour.iterrows():
        print(f"{int(hour):02d} {row.pred:.3f} {row.actual:.3f} {row.gap:+.3f}")


def without_weather(model, test: pd.DataFrame, y_true: np.ndarray, full_ap: float) -> None:
    blind = test[FEATURES].copy()
    for column in WEATHER:
        if column in CATEGORIES:
            blind[column] = pd.Categorical([pd.NA] * len(blind), categories=test[column].cat.categories)
        else:
            blind[column] = np.nan
    blind_ap = average_precision_score(y_true, model.predict_proba(blind)[:, 1])
    print(f"without weather PR-AUC {blind_ap:.4f} full {full_ap:.4f} drop {full_ap - blind_ap:.4f}")


def main() -> None:
    print("load", flush=True)
    train, test = load()
    check_columns(train)
    del train
    check_history()
    model = joblib.load(MODELS / "lightgbm.joblib")["model"]
    probability = model.predict_proba(test[FEATURES])[:, 1]
    y_true = test["late"].to_numpy()
    full_ap = average_precision_score(y_true, probability)
    print(f"lightgbm PR-AUC {full_ap:.4f}")
    calibration(y_true, probability)
    mistakes(test, probability)
    without_weather(model, test, y_true, full_ap)


if __name__ == "__main__":
    main()
