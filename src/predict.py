"""Вероятность опоздания рейса, который ещё не вылетел.

На вход: аэропорт вылета, аэропорт прилёта, дата и час, код авиакомпании.
Погода — средняя для этого месяца и часа по архиву, не прогноз.
История опозданий — все долетевшие рейсы по сентябрь 2026.
"""

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
WEATHER = ROOT / "data" / "raw" / "weather"
FLIGHTS = INTERIM / "flights"
MODELS = ROOT / "models"
CONTEXT = MODELS / "predict_context.joblib"

# Те же поля, что при обучении. Не импортируем train_lightgbm:
# вместе с ним на сайт поднимаются графики и весь учебный код.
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
WEATHER_NOTE = "Погода здесь средняя для этого месяца и часа по архиву 2025–2026, не прогноз."

RAW_WEATHER = {
    "temperature_2m": "temp_c",
    "precipitation": "precip_mm",
    "wind_speed_10m": "wind_kmh",
    "wind_gusts_10m": "gust_kmh",
    "cloud_cover": "cloud_pct",
}

_CONTEXT = None


def _levels() -> dict:
    train = pd.read_parquet(INTERIM / "train.parquet", columns=CATEGORIES)
    return {column: train[column].dropna().unique().tolist() for column in CATEGORIES}


def _history() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    frames = [
        pd.read_parquet(path, columns=["Origin", "Dest", "late", "Distance"])
        for path in (INTERIM / "train.parquet", INTERIM / "test.parquet")
    ]
    flights = pd.concat(frames, ignore_index=True)
    route = flights.groupby(["Origin", "Dest"], sort=False).agg(
        n=("late", "size"),
        rate=("late", "mean"),
        distance=("Distance", "median"),
    )
    origin = flights.groupby("Origin", sort=False)["late"].agg(n="size", rate="mean")
    dest = flights.groupby("Dest", sort=False)["late"].agg(n="size", rate="mean")
    return route, origin, dest


def _arrival_hours() -> tuple[pd.Series, pd.Series]:
    parts = [
        pd.read_parquet(path, columns=["Origin", "Dest", "dep_hour", "arr_hour"])
        for path in sorted(FLIGHTS.glob("*.parquet"))
    ]
    flights = pd.concat(parts, ignore_index=True)
    delta = (flights["arr_hour"].astype(int) - flights["dep_hour"].astype(int)) % 24
    flights = flights.assign(delta=delta, dep_hour=flights["dep_hour"].astype(int))
    by_hour = flights.groupby(["Origin", "Dest", "dep_hour"], sort=False)["delta"].median()
    by_route = flights.groupby(["Origin", "Dest"], sort=False)["delta"].median()
    by_hour = {(origin, dest, int(hour)): float(value) for (origin, dest, hour), value in by_hour.items()}
    by_route = {(origin, dest): float(value) for (origin, dest), value in by_route.items()}
    return by_hour, by_route


def _typical_weather() -> pd.DataFrame:
    pieces = []
    for path in sorted(WEATHER.glob("*.parquet")):
        frame = pd.read_parquet(path)
        frame["month"] = frame["time"].dt.month.astype("int8")
        frame["hour"] = frame["time"].dt.hour.astype("int8")
        grouped = frame.groupby(["airport", "month", "hour"], sort=False)
        means = grouped[list(RAW_WEATHER)].mean()
        codes = grouped["weather_code"].agg(
            lambda series: int(np.bincount(series.dropna().astype(int)).argmax())
        )
        means = means.rename(columns=RAW_WEATHER)
        means["weather_code"] = codes
        means = means.reset_index()
        means["month"] = means["month"].astype(int)
        means["hour"] = means["hour"].astype(int)
        pieces.append(means.set_index(["airport", "month", "hour"]))
    return pd.concat(pieces)


def _airports() -> pd.DataFrame:
    return pd.read_parquet(INTERIM / "airports.parquet", columns=["airport", "lat", "lon"]).set_index("airport")


def _miles(airports: pd.DataFrame, origin: str, dest: str) -> float:
    if origin not in airports.index or dest not in airports.index:
        return np.nan
    lat1, lon1 = airports.loc[origin, ["lat", "lon"]]
    lat2, lon2 = airports.loc[dest, ["lat", "lon"]]
    phi1, phi2 = np.radians([lat1, lat2])
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return float(2 * 3958.8 * np.arcsin(np.sqrt(a)))


def build_context() -> dict:
    print("context", flush=True)
    bundle = joblib.load(MODELS / "lightgbm.joblib")
    route, origin, dest = _history()
    by_hour, by_route = _arrival_hours()
    context = {
        "model": bundle["model"],
        "levels": _levels(),
        "route": route,
        "origin": origin,
        "dest": dest,
        "arrival_by_hour": by_hour,
        "arrival_by_route": by_route,
        "weather": _typical_weather(),
        "airports": _airports(),
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(context, CONTEXT)
    return context


def context() -> dict:
    global _CONTEXT
    if _CONTEXT is None:
        if CONTEXT.exists():
            _CONTEXT = joblib.load(CONTEXT)
        else:
            _CONTEXT = build_context()
    return _CONTEXT


def _arrival_hour(ctx: dict, origin: str, dest: str, dep_hour: int) -> int:
    by_hour = ctx["arrival_by_hour"]
    key = (origin, dest, dep_hour)
    if key in by_hour:
        delta = by_hour[key]
    elif (origin, dest) in ctx["arrival_by_route"]:
        delta = ctx["arrival_by_route"][(origin, dest)]
    else:
        delta = 0.0
    return int(round((dep_hour + delta) % 24)) % 24


def _weather(ctx: dict, airport: str, month: int, hour: int, prefix: str) -> dict:
    table = ctx["weather"]
    key = (airport, month, hour)
    empty = {
        f"{prefix}_temp_c": np.nan,
        f"{prefix}_precip_mm": np.nan,
        f"{prefix}_wind_kmh": np.nan,
        f"{prefix}_gust_kmh": np.nan,
        f"{prefix}_cloud_pct": np.nan,
        f"{prefix}_weather_code": np.nan,
    }
    if key not in table.index:
        return empty
    row = table.loc[key]
    return {
        f"{prefix}_temp_c": float(row["temp_c"]),
        f"{prefix}_precip_mm": float(row["precip_mm"]),
        f"{prefix}_wind_kmh": float(row["wind_kmh"]),
        f"{prefix}_gust_kmh": float(row["gust_kmh"]),
        f"{prefix}_cloud_pct": float(row["cloud_pct"]),
        f"{prefix}_weather_code": int(row["weather_code"]),
    }


def _features(ctx: dict, origin: str, dest: str, departure: datetime, carrier: str) -> pd.DataFrame:
    dep_hour = departure.hour
    route = ctx["route"]
    if (origin, dest) in route.index:
        route_row = route.loc[(origin, dest)]
        distance = float(route_row["distance"])
        route_n = int(route_row["n"])
        route_rate = float(route_row["rate"])
    else:
        distance = _miles(ctx["airports"], origin, dest)
        route_n = 0
        route_rate = np.nan
    origin_row = ctx["origin"]
    dest_row = ctx["dest"]
    values = {
        "carrier": carrier,
        "Origin": origin,
        "Dest": dest,
        "DayOfWeek": departure.weekday() + 1,
        "dep_hour": dep_hour,
        "Distance": distance,
        "origin_late_n": int(origin_row.loc[origin, "n"]) if origin in origin_row.index else 0,
        "origin_late_rate": float(origin_row.loc[origin, "rate"]) if origin in origin_row.index else np.nan,
        "dest_late_n": int(dest_row.loc[dest, "n"]) if dest in dest_row.index else 0,
        "dest_late_rate": float(dest_row.loc[dest, "rate"]) if dest in dest_row.index else np.nan,
        "route_late_n": route_n,
        "route_late_rate": route_rate,
    }
    values.update(_weather(ctx, origin, departure.month, dep_hour, "origin"))
    arrival = _arrival_hour(ctx, origin, dest, dep_hour)
    values.update(_weather(ctx, dest, departure.month, arrival, "dest"))
    frame = {column: pd.Categorical([values[column]], categories=ctx["levels"][column]) for column in CATEGORIES}
    frame.update({column: [values[column]] for column in NUMBERS})
    return pd.DataFrame(frame)[FEATURES]


def predict_delay(origin: str, dest: str, departure: datetime, carrier: str) -> dict:
    """Вернуть вероятность опоздания на 15 минут и больше."""
    origin = origin.strip().upper()
    dest = dest.strip().upper()
    carrier = carrier.strip().upper()
    ctx = context()
    frame = _features(ctx, origin, dest, departure, carrier)
    probability = float(ctx["model"].predict_proba(frame)[0, 1])
    return {
        "probability": probability,
        "percent": round(probability * 100, 1),
        "weather_note": WEATHER_NOTE,
    }


if __name__ == "__main__":
    stored = build_context()
    from train_lightgbm import load

    _, test = load()
    sample = test.iloc[[1000]]
    reference = float(stored["model"].predict_proba(sample[FEATURES])[0, 1])
    rebuilt = {
        column: pd.Categorical(sample[column].astype(object), categories=stored["levels"][column])
        for column in CATEGORIES
    }
    rebuilt.update({column: sample[column].to_numpy() for column in NUMBERS})
    rebuilt = pd.DataFrame(rebuilt)[FEATURES]
    again = float(stored["model"].predict_proba(rebuilt)[0, 1])
    print(f"encoding {reference:.6f} {again:.6f}")
    evening = predict_delay("ATL", "LAX", datetime(2026, 12, 7, 18), "DL")
    morning = predict_delay("ATL", "LAX", datetime(2026, 12, 7, 7), "DL")
    print("evening", evening)
    print("morning", morning)
