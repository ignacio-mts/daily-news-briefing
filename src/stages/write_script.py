import argparse
import os
import json
import logging
from dotenv import load_dotenv

import yaml

from src.core.config_file import load_config_file
from rich.console import Console
from rich.panel import Panel

from src.core.daily_quote import QUOTE_HISTORY_PATH, quote_for_briefing
from src.core.radio_script_writer import RadioScriptWriter
from src.core.weather import WeatherForecast

logger = logging.getLogger("news_briefing")
console = Console()


def _load_config() -> dict:
    try:
        return load_config_file()
    except Exception:
        return {}


def _get_latest_harvest_dir() -> str | None:
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None


def run_write_script(target_dir: str = None) -> str | None:
    """
    Loads redactions.json and rewrites it into a radio script via RadioScriptWriter (LLM).
    Saves the result to radio_script.txt and returns its path.
    """
    load_dotenv()

    if not target_dir:
        target_dir = _get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None

    console.print(Panel(
        f"[bold blue]Writing Radio Script[/bold blue]\n"
        f"Target: [yellow]{target_dir}[/yellow]",
        title="News Briefing"
    ))

    redactions_file = os.path.join(target_dir, "redactions.json")
    if not os.path.exists(redactions_file):
        console.print("[bold red]Missing redactions.json — run the redact stage first.[/bold red]")
        return None

    try:
        with open(redactions_file, "r") as f:
            redactions_data = json.load(f)
    except Exception as e:
        console.print(f"[bold red]Failed to load redactions.json: {e}[/bold red]")
        return None

    config = _load_config()
    project_cfg = config.get("project", {})
    categories_cfg = config.get("categories", {})
    category_display_names = {
        cat: cfg.get("display_name", cat)
        for cat, cfg in categories_cfg.items()
    }
    category_order = project_cfg.get("category_order", [])
    reader_profile = project_cfg.get("reader_profile", "")

    # Optional weather block — produced by the fetch_weather stage.
    weather: WeatherForecast | None = None
    weather_file = os.path.join(target_dir, "weather.json")
    if os.path.exists(weather_file):
        try:
            with open(weather_file, "r") as f:
                weather = WeatherForecast.from_dict(json.load(f))
        except Exception as e:
            console.print(f"[bold yellow]Warning: could not load weather.json ({e}) — skipping weather block.[/bold yellow]")

    daily_quote = None
    try:
        daily_quote = quote_for_briefing(
            os.path.basename(target_dir), path=QUOTE_HISTORY_PATH
        )
    except Exception as e:
        console.print(
            f"[bold yellow]Warning: frase del día unavailable ({e}) — continuing without it.[/bold yellow]"
        )

    console.rule("[bold cyan]Step 6a: Writing Radio Script (Gemini LLM)[/bold cyan]")
    try:
        writer = RadioScriptWriter()
        radio_script = writer.write_script(
            redactions_data,
            category_display_names,
            folder_name=os.path.basename(target_dir),
            weather=weather,
            reader_profile=reader_profile,
            category_order=category_order,
            daily_quote=daily_quote,
        )
    except Exception as e:
        console.print(f"[bold red]Failed to generate radio script: {e}[/bold red]")
        return None

    script_path = os.path.join(target_dir, "radio_script.txt")
    with open(script_path, "w") as f:
        f.write(radio_script)

    console.print(Panel(
        f"[bold green]Radio script ready![/bold green]\n"
        f"Path: [blue]{script_path}[/blue]",
        title="Success"
    ))
    return script_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the write_script stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    run_write_script(args.dir)
