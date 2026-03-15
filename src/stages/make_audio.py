import argparse
import os
import json
import logging
from dotenv import load_dotenv

import yaml
from rich.console import Console
from rich.panel import Panel

from src.core.radio_script_writer import RadioScriptWriter
from src.core.audio_maker import AudioMaker

logger = logging.getLogger("news_briefing")
console = Console()


def _load_config() -> dict:
    try:
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    except Exception:
        return {}


def _get_latest_harvest_dir() -> str | None:
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None


def run_make_audio(target_dir: str = None):
    """
    Runs the make_audio stage:
      1. Loads redactions.json
      2. Rewrites it into a natural radio script via RadioScriptWriter (LLM)
      3. Synthesizes audio via AudioMaker (Gemini TTS)
    """
    load_dotenv()

    if not target_dir:
        target_dir = _get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None

    console.print(Panel(
        f"[bold blue]Starting Audio Generation Stage[/bold blue]\n"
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
    tts_cfg = config.get("tts", {})
    categories_cfg = config.get("categories", {})

    # Build display name map for the script writer
    category_display_names = {
        cat: cfg.get("display_name", cat)
        for cat, cfg in categories_cfg.items()
    }

    # --- Step 1: Write the radio script ---
    console.rule("[bold cyan]Step 6a: Writing Radio Script (Gemini LLM)[/bold cyan]")
    try:
        writer = RadioScriptWriter()
        radio_script = writer.write_script(
            redactions_data,
            category_display_names,
            folder_name=os.path.basename(target_dir),
        )
    except Exception as e:
        console.print(f"[bold red]Failed to generate radio script: {e}[/bold red]")
        return None

    # Save the script alongside the audio for reference / debugging
    script_path = os.path.join(target_dir, "radio_script.txt")
    with open(script_path, "w") as f:
        f.write(radio_script)
    console.print(f"[dim]Radio script saved → {script_path}[/dim]")

    # --- Step 2: Synthesize audio ---
    console.rule("[bold cyan]Step 6b: Synthesizing Audio (Gemini TTS)[/bold cyan]")
    try:
        maker = AudioMaker(
            model=tts_cfg.get("model", "gemini-2.5-pro-preview-tts"),
            voice=tts_cfg.get("voice", "Charon"),
            system_instruction=tts_cfg.get(
                "system_instruction",
                (
                    "Hablá en español rioplatense neutro, con el ritmo y la cadencia "
                    "de un conductor de radio informativa de Buenos Aires. "
                    "El tono es cálido, claro y profesional."
                ),
            ),
        )
    except Exception as e:
        console.print(f"[bold red]Failed to initialize AudioMaker: {e}[/bold red]")
        return None

    timestamp_str = os.path.basename(target_dir)
    output_filename = f"briefing_audio_{timestamp_str[:13]}.wav"
    output_path = os.path.join(target_dir, output_filename)

    console.print("[dim]Synthesizing audio — this may take a minute...[/dim]")
    result_path = maker.generate_audio(radio_script, output_path)

    if result_path:
        console.print(Panel(
            f"[bold green]Audio Briefing Ready![/bold green]\n"
            f"Path: [blue]{result_path}[/blue]",
            title="Success"
        ))
        return result_path
    else:
        console.print("[bold red]Failed to generate the audio file.[/bold red]")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the make_audio stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()

    run_make_audio(args.dir)
