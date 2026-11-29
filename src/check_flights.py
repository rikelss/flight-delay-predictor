"""Сверить модель с 16 рейсами августа и сентября 2026.

Рейсы не входили в обучение. Вероятность считается по тем же признакам,
что и на проверке: история только до этого рейса и погода в плановый час.
"""

from pathlib import Path

import joblib
import pandas as pd

from train_lightgbm import FEATURES, load

ROOT = Path(__file__).resolve().parents[1]
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]
PARTS = ((0, 6), (6, 12), (12, 18), (18, 24))


def written_date(day: pd.Timestamp) -> str:
    return f"{day.day} {MONTHS[day.month - 1]}"


def choose(frame: pd.DataFrame) -> pd.DataFrame:
    picked = []
    seen = set()
    ordered = frame.sort_values(["FlightDate", "carrier", "Origin", "Dest"], kind="mergesort")
    hour = ordered["dep_hour"].astype(int)
    for late in (0, 1):
        for start, end in PARTS:
            pool = ordered[(ordered["late"] == late) & (hour >= start) & (hour < end)]
            pool = pool.reset_index(drop=True)
            for quantile in (0.15, 0.8):
                cursor = int(quantile * (len(pool) - 1))
                while cursor < len(pool):
                    row = pool.iloc[cursor]
                    key = (row["carrier"], row["Origin"], row["Dest"], int(row["dep_hour"]))
                    if key not in seen:
                        seen.add(key)
                        picked.append(row)
                        break
                    cursor += 1
    return pd.DataFrame(picked)


def main() -> None:
    print("load", flush=True)
    _, test = load()
    model = joblib.load(ROOT / "models" / "lightgbm.joblib")["model"]
    print("score", len(test), flush=True)
    test = test.copy()
    test["probability"] = model.predict_proba(test[FEATURES])[:, 1]
    chosen = choose(test).sort_values(["FlightDate", "dep_hour"], kind="mergesort")
    print("date carrier route hour probability fact")
    hits = 0
    for _, row in chosen.iterrows():
        called_late = row["probability"] >= 0.5
        hit = called_late == bool(row["late"])
        hits += int(hit)
        fact = "опоздал" if row["late"] else "вовремя"
        print(
            f"{written_date(row['FlightDate'])} {row['carrier']} {row['Origin']}-{row['Dest']} "
            f"{int(row['dep_hour']):02d}:00 {row['probability'] * 100:.1f}% {fact}"
        )
    print(f"rows {len(chosen)} side_of_50 {hits}")


if __name__ == "__main__":
    main()
