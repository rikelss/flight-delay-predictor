"""Координаты аэропортов США по коду IATA. Нужны, чтобы потом привязать погоду."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "airports" / "airports.csv"
OUT = ROOT / "data" / "interim" / "airports.parquet"


def codes(row: pd.Series) -> list[str]:
    found = []
    iata = row["iata_code"]
    ident = row["ident"]
    if isinstance(iata, str) and iata:
        found.append(iata)
    if isinstance(ident, str) and ident.startswith("K") and len(ident) == 4:
        found.append(ident[1:])
    return list(dict.fromkeys(found))


def main() -> None:
    frame = pd.read_csv(
        RAW,
        usecols=["ident", "iata_code", "name", "latitude_deg", "longitude_deg", "iso_country", "type"],
    )
    domestic = {"US", "PR", "VI", "GU", "AS", "MP"}
    frame = frame[frame["iso_country"].isin(domestic)].copy()
    frame["airport"] = frame.apply(codes, axis=1)
    frame = frame.explode("airport")
    frame = frame[frame["airport"].notna()]
    rank = {"large_airport": 0, "medium_airport": 1, "small_airport": 2}
    frame["_rank"] = frame["type"].map(rank).fillna(9)
    frame = frame.sort_values("_rank").drop_duplicates("airport")
    frame = frame.rename(columns={"latitude_deg": "lat", "longitude_deg": "lon"})
    frame = frame[["airport", "name", "lat", "lon", "iso_country"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT, index=False)
    print(f"airports {len(frame)}")


if __name__ == "__main__":
    main()
