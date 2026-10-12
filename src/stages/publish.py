import argparse
import os
import json
import logging
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel

from src.core.daily_quote import QUOTE_HISTORY_PATH, quote_for_briefing
from src.core.pdf_maker import PDFMaker
from src.core.llm_editor import BriefingItem
from src.core.weather import WeatherForecast

logger = logging.getLogger("news_briefing")
console = Console()

def get_latest_harvest_dir():
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None

def run_publish(target_dir: str = None):
    """
    Runs the publish stage specifically.
    """
    load_dotenv()
    
    if not target_dir:
        target_dir = get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None
    
    console.print(Panel(f"[bold blue]Starting Publish Stage[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]", title="News Briefing"))
    
    # Load redactions
    redactions_file = os.path.join(target_dir, "redactions.json")
    if not os.path.exists(redactions_file):
        console.print("[bold red]Missing redactions.json file[/bold red]")
        console.print("Please run the redact stage first.")
        return None
        
    try:
        with open(redactions_file, "r") as f:
            redactions_data = json.load(f)
            
        # Convert dictionaries back to BriefingItems
        final_content = {}
        for cat, items in redactions_data.items():
            final_content[cat] = [BriefingItem(**item) for item in items]
    except Exception as e:
        console.print(f"[bold red]Failed to load redactions.json: {e}[/bold red]")
        return None
        
    # Optional weather block — produced by the fetch_weather stage.
    weather: WeatherForecast | None = None
    weather_file = os.path.join(target_dir, "weather.json")
    if os.path.exists(weather_file):
        try:
            with open(weather_file, "r") as f:
                weather = WeatherForecast.from_dict(json.load(f))
        except Exception as e:
            console.print(f"[bold yellow]Warning: could not load weather.json ({e}) — skipping weather block.[/bold yellow]")

    publisher = PDFMaker()

    console.rule("[bold cyan]Step 5: Publishing[/bold cyan]")
    timestamp_str = os.path.basename(target_dir) # YYYYMMDD-HHMMSS
    ts_formatted = timestamp_str[:13]
    output_filename = f"briefing_{ts_formatted}.pdf"
    output_path = os.path.join(target_dir, output_filename)

    daily_quote = None
    try:
        daily_quote = quote_for_briefing(timestamp_str, path=QUOTE_HISTORY_PATH)
    except Exception as e:
        console.print(
            f"[bold yellow]Warning: frase del día unavailable ({e}) — continuing without it.[/bold yellow]"
        )

    if publisher.generate_pdf(
        final_content,
        output_path,
        folder_name=timestamp_str,
        weather=weather,
        daily_quote=daily_quote,
    ):
        console.print(Panel(f"[bold green]Briefing Ready![/bold green]\nPath: [blue]{output_path}[/blue]", title="Success"))
        return output_path
    else:
        console.print("[bold red]Failed to generate PDF.[/bold red]")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the news publish stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    
    run_publish(args.dir)
