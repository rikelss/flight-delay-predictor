"""Оставить в рейсах только то, что известно до вылета, и цель."""

import zipfile
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "bts"
OUT = Path(__file__).resolve().parents[1] / "data" / "interim" / "flights"

KEEP = [
    "FlightDate",
    "DayOfWeek",
    "Marketing_Airline_Network",
    "IATA_Code_Marketing_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "Distance",
    "ArrDel15",
    "Cancelled",
    "Diverted",
    "Duplicate",
]


def csv_name(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".csv")]
    if len(names) != 1:
        raise RuntimeError(f"{path.name}: expected one csv, got {names}")
    return names[0]


def prepare_month(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(
            archive.open(csv_name(path)),
            usecols=lambda column: column.strip().strip('"') in KEEP,
            low_memory=False,
        )
    frame.columns = [column.strip() for column in frame.columns]
    frame = frame[(frame["Cancelled"] == 0) & (frame["Diverted"] == 0)]
    if "Duplicate" in frame.columns:
        frame = frame[frame["Duplicate"].fillna("N") != "Y"]
    frame = frame[frame["ArrDel15"].notna()]
    frame["FlightDate"] = pd.to_datetime(frame["FlightDate"])
    frame["dep_hour"] = (frame["CRSDepTime"] // 100).astype("int16")
    frame["arr_hour"] = (frame["CRSArrTime"] // 100).astype("int16")
    frame["late"] = frame["ArrDel15"].astype("int8")
    frame = frame.drop(columns=["ArrDel15", "Cancelled", "Diverted", "Duplicate", "CRSDepTime", "CRSArrTime"])
    return frame


def prepare_ready() -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    for path in sorted(RAW.glob("*.zip")):
        target = OUT / f"{path.stem}.parquet"
        if target.exists() or not zipfile.is_zipfile(path):
            continue
        try:
            frame = prepare_month(path)
        except zipfile.BadZipFile:
            continue
        frame.to_parquet(target, index=False)
        written.append(f"{path.stem} rows={len(frame)} late={frame['late'].mean():.3f}")
    return written


if __name__ == "__main__":
    done = prepare_ready()
    print("\n".join(done) if done else "nothing ready")
