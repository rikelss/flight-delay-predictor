"""Почасовая погода аэропортов из архива Open-Meteo за весь период рейсов.

Время местное, чтобы его можно было склеить с плановым часом вылета и прилёта.
Уже скачанные аэропорты пропускаются.
"""

import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
FLIGHTS = ROOT / "data" / "interim" / "flights"
AIRPORTS = ROOT / "data" / "interim" / "airports.parquet"
OUT = ROOT / "data" / "raw" / "weather"
URL = "https://archive-api.open-meteo.com/v1/archive"
START = "2025-01-01"
END = "2026-09-30"
HOURLY = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "weather_code",
]


def needed_airports() -> pd.DataFrame:
    codes: set[str] = set()
    for path in sorted(FLIGHTS.glob("*.parquet")):
        frame = pd.read_parquet(path, columns=["Origin", "Dest"])
        codes.update(frame["Origin"].dropna().unique())
        codes.update(frame["Dest"].dropna().unique())
    airports = pd.read_parquet(AIRPORTS)
    return airports[airports["airport"].isin(codes)].sort_values("airport")


def fetch(airport: str, lat: float, lon: float) -> None:
    destination = OUT / f"{airport}.parquet"
    if destination.exists():
        print(f"skip {airport}", flush=True)
        return
    response = requests.get(
        URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": START,
            "end_date": END,
            "hourly": ",".join(HOURLY),
            "timezone": "auto",
        },
        timeout=90,
    )
    response.raise_for_status()
    payload = response.json()
    hourly = payload.get("hourly")
    if not hourly:
        raise RuntimeError(payload.get("reason", "no hourly data"))
    frame = pd.DataFrame(hourly)
    frame.insert(0, "airport", airport)
    frame["time"] = pd.to_datetime(frame["time"])
    frame.to_parquet(destination, index=False)
    print(f"ok {airport} {len(frame)}", flush=True)
    time.sleep(2)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    airports = needed_airports()
    print(f"airports {len(airports)}", flush=True)
    for row in airports.itertuples(index=False):
        for attempt in range(1, 8):
            try:
                fetch(row.airport, row.lat, row.lon)
                break
            except requests.HTTPError as error:
                status = error.response.status_code if error.response is not None else 0
                wait = 90 if status == 429 else 5
                print(f"retry {row.airport} {attempt}: HTTP {status}", flush=True)
                time.sleep(wait)
            except (requests.RequestException, RuntimeError) as error:
                print(f"retry {row.airport} {attempt}: {error}", flush=True)
                time.sleep(5)
        else:
            print(f"FAILED {row.airport}", flush=True)


if __name__ == "__main__":
    main()
