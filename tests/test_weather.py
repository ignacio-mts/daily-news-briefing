"""Diagnostic script for the weather module.

Run with: uv run python tests/test_weather.py
"""
import sys
from unittest.mock import patch

from src.core.weather import (
    DayForecast,
    WeatherForecast,
    describe_wmo,
    fetch_weather,
    format_for_script,
)

_PASS = "\033[92m✓\033[0m"
_FAIL = "\033[91m✗\033[0m"


def test_wmo_mapping() -> bool:
    """Known WMO codes map to Spanish phrases; unknown codes get a safe fallback."""
    cases = [
        (0, "cielo despejado"),
        (3, "nublado"),
        (61, "lluvia leve"),
        (95, "tormenta"),
        (999, "condiciones variables"),  # unknown → fallback
    ]
    for code, expected in cases:
        got = describe_wmo(code)
        if got != expected:
            print(f"  {_FAIL} WMO {code}: expected '{expected}', got '{got}'")
            return False
    print(f"  {_PASS} WMO mapping ({len(cases)} codes)")
    return True


def test_fetch_real() -> bool:
    """Hit Open-Meteo for Buenos Aires and validate the shape."""
    weather = fetch_weather(lat=-34.6037, lon=-58.3816, location_name="Buenos Aires")
    if weather is None:
        print(f"  {_FAIL} fetch_weather returned None (API down or network blocked?)")
        return False
    if not isinstance(weather.today, DayForecast):
        print(f"  {_FAIL} today is not a DayForecast: {type(weather.today)}")
        return False
    if not (-30 <= weather.today.temp_max <= 50):
        print(f"  {_FAIL} today.temp_max out of plausible range: {weather.today.temp_max}")
        return False
    if not weather.upcoming:
        print(f"  {_FAIL} no upcoming days in forecast")
        return False
    print(
        f"  {_PASS} Open-Meteo responded — "
        f"hoy {weather.today.temp_max:.0f}°/{weather.today.temp_min:.0f}°C "
        f"({weather.today.condition}), {len(weather.upcoming)} días siguientes"
    )
    return True


def test_fetch_failure_returns_none() -> bool:
    """When the HTTP call fails, fetch_weather returns None instead of raising."""
    with patch("src.core.weather.requests.get", side_effect=ConnectionError("network down")):
        result = fetch_weather(lat=-34.6037, lon=-58.3816)
    if result is not None:
        print(f"  {_FAIL} expected None on network failure, got {result!r}")
        return False
    print(f"  {_PASS} network failure returns None (pipeline-safe)")
    return True


def test_format_for_script_mentions_celsius_and_days() -> bool:
    """The script-facing text includes today's max/min and at least one upcoming day."""
    weather = WeatherForecast(
        location_name="Buenos Aires",
        today=DayForecast(
            date="2026-06-04",
            temp_max=18.0,
            temp_min=9.0,
            precip_prob=20,
            condition="parcialmente nublado",
        ),
        upcoming=[
            DayForecast(
                date="2026-06-05",
                temp_max=16.0,
                temp_min=8.0,
                precip_prob=40,
                condition="lluvia leve",
            ),
        ],
        current_temp=12.0,
        current_condition="nublado",
    )
    text = format_for_script(weather)
    required = ["máxima 18", "mínima 9", "parcialmente nublado", "lluvia leve"]
    missing = [s for s in required if s not in text]
    if missing:
        print(f"  {_FAIL} script text missing: {missing}\n      got: {text!r}")
        return False
    print(f"  {_PASS} format_for_script includes Celsius and upcoming days")
    return True


if __name__ == "__main__":
    print("─" * 50)
    print("Weather Module Diagnostics")
    print("─" * 50)

    print("\nUnit checks:")
    ok_mapping = test_wmo_mapping()
    ok_failure = test_fetch_failure_returns_none()
    ok_format = test_format_for_script_mentions_celsius_and_days()

    print("\nLive API (Open-Meteo):")
    ok_live = test_fetch_real()

    all_ok = ok_mapping and ok_failure and ok_format and ok_live
    print("\n" + "─" * 50)
    print(f"Summary: {'all passed' if all_ok else 'some checks failed'}")
    sys.exit(0 if all_ok else 1)
