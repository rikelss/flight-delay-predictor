"""Собрать обучающую и проверочную таблицы.

Погода клеится к плановому часу вылета и прилёта. Доля опозданий аэропорта
и маршрута считается только по рейсам, которые уже случились раньше.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FLIGHTS = ROOT / "data" / "interim" / "flights"
WEATHER = ROOT / "data" / "raw" / "weather"
OUT = ROOT / "data" / "interim"
TRAIN_END = pd.Timestamp("2026-07-31")

WEATHER_COLUMNS = {
    "temperature_2m": "temp_c",
    "precipitation": "precip_mm",
    "wind_speed_10m": "wind_kmh",
    "wind_gusts_10m": "gust_kmh",
    "cloud_cover": "cloud_pct",
    "weather_code": "weather_code",
}


def load_flights() -> pd.DataFrame:
    frame = pd.concat(
        (pd.read_parquet(path) for path in sorted(FLIGHTS.glob("*.parquet"))),
        ignore_index=True,
    )
    frame = frame.rename(columns={"IATA_Code_Marketing_Airline": "carrier"})
    frame = frame.drop(columns=["Marketing_Airline_Network"])
    return frame.sort_values(["FlightDate", "dep_hour"], kind="mergesort")


def load_weather() -> pd.DataFrame:
    frame = pd.concat(
        (
            pd.read_parquet(path, columns=["airport", "time", *WEATHER_COLUMNS])
            for path in sorted(WEATHER.glob("*.parquet"))
        ),
        ignore_index=True,
    )
    frame = frame.rename(columns=WEATHER_COLUMNS)
    frame["time"] = frame["time"].astype("datetime64[ns]")
    for column in ("temp_c", "precip_mm", "wind_kmh", "gust_kmh"):
        frame[column] = frame[column].astype("float32")
    frame["cloud_pct"] = frame["cloud_pct"].astype("int16")
    frame["weather_code"] = frame["weather_code"].astype("int16")
    return frame


def scheduled_times(frame: pd.DataFrame) -> pd.DataFrame:
    dep_hour = frame["dep_hour"].astype("int16")
    arr_hour = frame["arr_hour"].astype("int16")
    dep_day = (dep_hour >= 24).astype("int16")
    arr_day = ((arr_hour >= 24) | (arr_hour < dep_hour)).astype("int16")
    frame["dep_time"] = frame["FlightDate"] + pd.to_timedelta(dep_hour % 24, unit="h")
    frame["dep_time"] = frame["dep_time"] + pd.to_timedelta(dep_day, unit="D")
    frame["arr_time"] = frame["FlightDate"] + pd.to_timedelta(arr_hour % 24, unit="h")
    frame["arr_time"] = frame["arr_time"] + pd.to_timedelta(arr_day, unit="D")
    return frame


def attach_weather(frame: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    origin = weather.rename(columns={"airport": "Origin", "time": "dep_time"})
    origin = origin.rename(columns={name: f"origin_{name}" for name in WEATHER_COLUMNS.values()})
    dest = weather.rename(columns={"airport": "Dest", "time": "arr_time"})
    dest = dest.rename(columns={name: f"dest_{name}" for name in WEATHER_COLUMNS.values()})
    frame = frame.merge(origin, on=["Origin", "dep_time"], how="left")
    frame = frame.merge(dest, on=["Dest", "arr_time"], how="left")
    return frame.drop(columns=["dep_time", "arr_time"])


def add_history(frame: pd.DataFrame, keys: list[str], prefix: str) -> None:
    past_n = frame.groupby(keys, sort=False)["late"].cumcount()
    past_sum = frame.groupby(keys, sort=False)["late"].cumsum() - frame["late"]
    frame[f"{prefix}_late_n"] = past_n.astype("int32")
    frame[f"{prefix}_late_rate"] = (past_sum / past_n.where(past_n > 0)).astype("float32")


def main() -> None:
    print("load flights", flush=True)
    flights = load_flights()
    print("history", len(flights), flush=True)
    add_history(flights, ["Origin"], "origin")
    add_history(flights, ["Dest"], "dest")
    add_history(flights, ["Origin", "Dest"], "route")
    print("weather", flush=True)
    flights = scheduled_times(flights)
    flights = attach_weather(flights, load_weather())
    origin_hit = flights["origin_temp_c"].notna().mean()
    dest_hit = flights["dest_temp_c"].notna().mean()
    train = flights[flights["FlightDate"] <= TRAIN_END]
    test = flights[flights["FlightDate"] > TRAIN_END]
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_parquet(OUT / "train.parquet", index=False)
    test.to_parquet(OUT / "test.parquet", index=False)
    print(f"train {len(train)} late={train['late'].mean():.3f}")
    print(f"test {len(test)} late={test['late'].mean():.3f}")
    print(f"origin weather {origin_hit:.3f} dest weather {dest_hit:.3f}")


if __name__ == "__main__":
    main()
