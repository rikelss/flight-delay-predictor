"""Страница: вероятность опоздания рейса и как она меняется по часам."""

import sys
from datetime import datetime, time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_HOUR_WHEEL = components.declare_component("hour_wheel", path=str(Path(__file__).parent / "hour_wheel"))

from predict import WEATHER_NOTE, context, predict_delay

CARRIERS = {
    "AA": "American",
    "AS": "Alaska",
    "B6": "JetBlue",
    "DL": "Delta",
    "F9": "Frontier",
    "G4": "Allegiant",
    "HA": "Hawaiian",
    "NK": "Spirit",
    "UA": "United",
    "WN": "Southwest",
}
MONTHS = [
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
]


@st.cache_resource
def model_context() -> dict:
    return context()


def carrier_label(code: str) -> str:
    name = CARRIERS.get(code)
    if name is None:
        return code
    return f"{code} — {name}"


def written_date(day) -> str:
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def part_of_day(hour: int) -> str:
    if hour < 6:
        return "ночь"
    if hour < 12:
        return "утро"
    if hour < 18:
        return "день"
    return "вечер"


def hour_label(hour: int) -> str:
    return f"{hour:02d}:00, {part_of_day(hour)}"


def choose_hour(flight: tuple) -> int:
    if "hour" not in st.session_state:
        st.session_state.hour = 18
    st.markdown("**Час вылета**")
    picked = _HOUR_WHEEL(
        value=int(st.session_state.hour),
        key="hour_wheel",
        default=int(st.session_state.hour),
        height=180,
    )
    if picked is not None and int(picked) != int(st.session_state.hour):
        st.session_state.hour = int(picked)
        forecast = st.session_state.get("forecast")
        saved = None if forecast is None or "table" not in forecast else (
            forecast["origin"],
            forecast["dest"],
            forecast["carrier"],
            forecast["day"],
        )
        if saved == flight:
            forecast["hour"] = int(picked)
        st.rerun()
    return int(st.session_state.hour)


def forecast_day(origin: str, dest: str, day, carrier: str) -> pd.DataFrame:
    rows = []
    for hour in range(24):
        departure = datetime.combine(day, time(hour=hour))
        result = predict_delay(origin, dest, departure, carrier)
        rows.append({"час": hour, "вероятность": result["percent"]})
    return pd.DataFrame(rows)


def hour_chart(frame: pd.DataFrame, hour: int) -> alt.Chart:
    shown = frame.copy()
    shown["метка"] = shown["час"].map(lambda value: f"{int(value):02d}")
    order = [f"{value:02d}" for value in range(23, -1, -1)]
    axis = alt.Axis(
        labelAngle=0,
        labelAlign="right",
        labelFontSize=13,
        labelPadding=6,
        labelOverlap=False,
        titlePadding=12,
    )
    y = alt.Y("метка:N", title="Час вылета", sort=order, axis=axis)
    x = alt.X("вероятность:Q", title="Вероятность, %", scale=alt.Scale(domain=[0, 100]))
    line = (
        alt.Chart(shown)
        .mark_line(color="#3d6f8a", point=alt.OverlayMarkDef(color="#3d6f8a", size=50))
        .encode(
            x=x,
            y=y,
            tooltip=[
                alt.Tooltip("метка:N", title="Час"),
                alt.Tooltip("вероятность:Q", title="Вероятность, %"),
            ],
        )
    )
    chosen = shown[shown["час"] == hour]
    mark = (
        alt.Chart(chosen)
        .mark_circle(size=160, color="#c46b4a")
        .encode(y=alt.Y("метка:N", sort=order), x="вероятность:Q")
    )
    return (line + mark).properties(height=520)


st.set_page_config(page_title="Опоздает ли рейс", layout="centered")
st.title("Опоздает ли рейс")
st.write("Внутренний рейс по США. Оценка, прилетит ли он на 15 минут позже плана или ещё сильнее.")

stored = model_context()
airports = sorted(set(stored["levels"]["Origin"]) | set(stored["levels"]["Dest"]))
carriers = sorted(stored["levels"]["carrier"], key=lambda code: CARRIERS.get(code, code))
if "forecast" not in st.session_state:
    st.session_state.forecast = None

with st.container(border=True):
    origin_col, dest_col = st.columns(2)
    origin = origin_col.selectbox("Откуда", airports, index=airports.index("ATL"))
    dest = dest_col.selectbox("Куда", airports, index=airports.index("LAX"))
    carrier_col, date_col = st.columns(2)
    carrier = carrier_col.selectbox("Авиакомпания", carriers, index=carriers.index("DL"), format_func=carrier_label)
    day = date_col.date_input("Дата", value=datetime(2026, 12, 7).date())
    hour = choose_hour((origin, dest, carrier, day))
    st.caption("Вечером рейсы опаздывают чаще, чем ранним утром.")
    submitted = st.button("Посчитать", type="primary")

if submitted:
    if origin == dest:
        st.session_state.forecast = {"error": "Нужны разные аэропорты вылета и прилёта."}
    else:
        table = forecast_day(origin, dest, day, carrier)
        st.session_state.forecast = {
            "table": table,
            "hour": hour,
            "origin": origin,
            "dest": dest,
            "carrier": carrier,
            "day": day,
        }

forecast = st.session_state.forecast
if forecast is None:
    st.write("Выберите рейс и нажмите «Посчитать».")
elif "error" in forecast:
    st.warning(forecast["error"])
else:
    percent = float(forecast["table"].loc[forecast["table"]["час"] == forecast["hour"], "вероятность"].iloc[0])
    st.subheader(
        f"{carrier_label(forecast['carrier'])}, {forecast['origin']} → {forecast['dest']}, "
        f"{written_date(forecast['day'])}, {hour_label(forecast['hour'])}"
    )
    st.metric("Вероятность опоздания на 15+ минут", f"{percent:.1f}%")
    st.caption("Это оценка, а не гарантия.")
    st.caption(WEATHER_NOTE)
    st.subheader("Как меняется вероятность по часам вылета")
    st.altair_chart(hour_chart(forecast["table"], forecast["hour"]), use_container_width=True)
