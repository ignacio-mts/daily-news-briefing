"""Weather forecast via Open-Meteo (free, no API key, metric units).

Used to prepend a short weather block to the daily briefing — both in the
radio script (right after the greeting) and in the PDF (under the header).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Any

import requests

logger = logging.getLogger("news_briefing")

_API_URL = "https://api.open-meteo.com/v1/forecast"
_TIMEOUT = 10

# WMO Weather interpretation codes (mapped to Rioplatense Spanish phrases).
# Reference: https://open-meteo.com/en/docs
_WMO_CODES: dict[int, str] = {
    0: "cielo despejado",
    1: "mayormente despejado",
    2: "parcialmente nublado",
    3: "nublado",
    45: "niebla",
    48: "niebla con escarcha",
    51: "llovizna leve",
    53: "llovizna",
    55: "llovizna intensa",
    56: "llovizna helada leve",
    57: "llovizna helada",
    61: "lluvia leve",
    63: "lluvia",
    65: "lluvia intensa",
    66: "lluvia helada leve",
    67: "lluvia helada",
    71: "nevada leve",
    73: "nevada",
    75: "nevada intensa",
    77: "granizo en gránulos",
    80: "chaparrones leves",
    81: "chaparrones",
    82: "chaparrones intensos",
    85: "chaparrones de nieve leves",
    86: "chaparrones de nieve",
    95: "tormenta",
    96: "tormenta con granizo leve",
    99: "tormenta con granizo",
}


def describe_wmo(code: int) -> str:
    """Maps a WMO weather code to a Spanish phrase, with a safe fallback."""
    return _WMO_CODES.get(int(code), "condiciones variables")


@dataclass
class DayForecast:
    date: str            # ISO date "YYYY-MM-DD"
    temp_max: float      # °C
    temp_min: float      # °C
    precip_prob: int     # 0–100
    condition: str       # Spanish phrase


@dataclass
class WeatherForecast:
    location_name: str
    today: DayForecast
    upcoming: list[DayForecast]   # next ~3 days
    current_temp: float | None = None
    current_condition: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "location_name": self.location_name,
            "current_temp": self.current_temp,
            "current_condition": self.current_condition,
            "today": asdict(self.today),
            "upcoming": [asdict(d) for d in self.upcoming],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WeatherForecast":
        return cls(
            location_name=data["location_name"],
            today=DayForecast(**data["today"]),
            upcoming=[DayForecast(**d) for d in data.get("upcoming", [])],
            current_temp=data.get("current_temp"),
            current_condition=data.get("current_condition"),
        )


def fetch_weather(
    lat: float,
    lon: float,
    location_name: str = "Buenos Aires",
    timezone: str = "America/Argentina/Buenos_Aires",
    forecast_days: int = 4,
) -> WeatherForecast | None:
    """Fetches current + multi-day forecast from Open-Meteo.

    Returns None on any failure — the caller should fall back to a briefing
    without weather rather than block the pipeline.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
        "timezone": timezone,
        "forecast_days": forecast_days,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    try:
        resp = requests.get(_API_URL, params=params, timeout=_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f"Weather fetch failed for {location_name}: {e}")
        return None

    try:
        daily = data["daily"]
        dates = daily["time"]
        tmax = daily["temperature_2m_max"]
        tmin = daily["temperature_2m_min"]
        pprob = daily["precipitation_probability_max"]
        codes = daily["weather_code"]

        if not dates:
            logger.warning("Weather response had empty daily series")
            return None

        days = [
            DayForecast(
                date=dates[i],
                temp_max=round(float(tmax[i]), 1),
                temp_min=round(float(tmin[i]), 1),
                precip_prob=int(pprob[i] if pprob[i] is not None else 0),
                condition=describe_wmo(codes[i]),
            )
            for i in range(len(dates))
        ]

        current = data.get("current") or {}
        return WeatherForecast(
            location_name=location_name,
            today=days[0],
            upcoming=days[1:],
            current_temp=(
                round(float(current["temperature_2m"]), 1)
                if current.get("temperature_2m") is not None
                else None
            ),
            current_condition=(
                describe_wmo(current["weather_code"])
                if current.get("weather_code") is not None
                else None
            ),
        )
    except (KeyError, IndexError, TypeError, ValueError) as e:
        logger.warning(f"Weather response had unexpected shape: {e}")
        return None


_DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def _day_label(iso_date: str) -> str:
    """Returns 'mañana', 'pasado mañana', or the weekday name for an ISO date."""
    from datetime import date as _date

    try:
        d = _date.fromisoformat(iso_date)
    except ValueError:
        return iso_date
    return _DAYS_ES[d.weekday()]


def format_for_script(weather: WeatherForecast) -> str:
    """Renders a compact, oral-friendly weather brief for the LLM prompt.

    The LLM will weave this into the script naturally — we just hand it
    the facts in plain Spanish, with temperatures already in Celsius.
    """
    today = weather.today
    lines = [
        f"Ubicación: {weather.location_name}.",
        (
            f"Hoy: máxima {today.temp_max:.0f} grados, mínima {today.temp_min:.0f}, "
            f"{today.condition}, probabilidad de lluvia {today.precip_prob} por ciento."
        ),
    ]
    if weather.current_temp is not None:
        lines.append(
            f"Ahora mismo: {weather.current_temp:.0f} grados, {weather.current_condition or ''}.".strip()
        )
    for d in weather.upcoming[:3]:
        label = _day_label(d.date)
        lines.append(
            f"{label.capitalize()}: máxima {d.temp_max:.0f}, mínima {d.temp_min:.0f}, "
            f"{d.condition}, lluvia {d.precip_prob} por ciento."
        )
    return "\n".join(lines)
