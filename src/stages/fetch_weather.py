"""Pipeline stage: fetch today's weather forecast and persist it.

Runs after redact and before write_script/publish so both downstream stages
can include the weather block. Non-fatal: if the API call fails, the
briefing is generated without weather rather than aborting the pipeline.
"""
import argparse
import json
import logging
import os

import yaml
from rich.console import Console
from rich.panel import Panel

from src.core.weather import fetch_weather

logger = logging.getLogger("news_briefing")
console = Console()


# Buenos Aires city center as default — overridable via config.yaml > weather.
_DEFAULT_LAT = -34.6037
_DEFAULT_LON = -58.3816
_DEFAULT_LOCATION_NAME = "Buenos Aires"
_DEFAULT_TIMEZONE = "America/Argentina/Buenos_Aires"


def _load_config() -> dict:
    try:
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _get_latest_harvest_dir() -> str | None:
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None


def run_fetch_weather(target_dir: str | None = None) -> str | None:
    """Fetches weather and writes `weather.json` to target_dir.

    Returns the file path on success, None on failure (caller should treat
    None as "skip weather block" rather than as a pipeline failure).
    """
    if not target_dir:
        target_dir = _get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None

    cfg = (_load_config().get("weather") or {})
    lat = float(cfg.get("latitude", _DEFAULT_LAT))
    lon = float(cfg.get("longitude", _DEFAULT_LON))
    location_name = cfg.get("location_name", _DEFAULT_LOCATION_NAME)
    timezone = cfg.get("timezone", _DEFAULT_TIMEZONE)
    forecast_days = int(cfg.get("forecast_days", 4))

    console.print(Panel(
        f"[bold blue]Fetching Weather[/bold blue]\n"
        f"Location: [yellow]{location_name}[/yellow] ({lat}, {lon})",
        title="News Briefing"
    ))

    weather = fetch_weather(
        lat=lat,
        lon=lon,
        location_name=location_name,
        timezone=timezone,
        forecast_days=forecast_days,
    )
    if weather is None:
        console.print("[bold yellow]Weather unavailable — briefing will be generated without it.[/bold yellow]")
        return None

    out_path = os.path.join(target_dir, "weather.json")
    with open(out_path, "w") as f:
        json.dump(weather.to_dict(), f, ensure_ascii=False, indent=2)

    today = weather.today
    console.print(Panel(
        f"[bold green]Weather ready![/bold green]\n"
        f"Hoy: [white]{today.temp_max:.0f}°/{today.temp_min:.0f}°C, "
        f"{today.condition}, lluvia {today.precip_prob}%[/white]\n"
        f"Path: [blue]{out_path}[/blue]",
        title="Success"
    ))
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch weather for the current briefing.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    run_fetch_weather(args.dir)
