import argparse
import os
import logging
import signal
from dotenv import load_dotenv

import yaml

from src.core.config_file import load_config_file
from rich.console import Console
from rich.panel import Panel

from src.core.audio_maker import AudioMaker

logger = logging.getLogger("news_briefing")
console = Console()

_STAGE_TIMEOUT_SECONDS = 15 * 60  # 15 minutes


class _StageTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _StageTimeout("Audio synthesis exceeded 15-minute timeout")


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


def run_make_audio(target_dir: str = None) -> str | None:
    """
    Synthesizes the radio_script.txt into audio via Gemini TTS.
    Requires write_script stage to have run first.
    """
    load_dotenv()

    if not target_dir:
        target_dir = _get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None

    console.print(Panel(
        f"[bold blue]Synthesizing Audio[/bold blue]\n"
        f"Target: [yellow]{target_dir}[/yellow]",
        title="News Briefing"
    ))

    script_path = os.path.join(target_dir, "radio_script.txt")
    if not os.path.exists(script_path):
        console.print("[bold red]Missing radio_script.txt — run the write_script stage first.[/bold red]")
        return None

    with open(script_path, "r") as f:
        radio_script = f.read()

    config = _load_config()
    tts_cfg = config.get("tts", {})
    el_cfg = tts_cfg.get("elevenlabs", {})
    backend = (os.getenv("TTS_BACKEND") or tts_cfg.get("backend") or "openrouter").strip().lower()

    console.rule(f"[bold cyan]Step 6b: Synthesizing Audio ({backend} TTS)[/bold cyan]")
    try:
        maker = AudioMaker(
            model=tts_cfg.get("model", "google/gemini-3.1-flash-tts-preview"),
            voice=tts_cfg.get("voice", "Aoede"),
            system_instruction=tts_cfg.get(
                "system_instruction",
                (
                    "Hablá en español rioplatense argentino, con el ritmo y la cadencia "
                    "de una conductora de radio informativa de Buenos Aires. "
                    "El tono es cálido, claro y profesional."
                ),
            ),
            backend=backend,
            elevenlabs_voice=el_cfg.get("voice_id", "4wDRKlxcHNOFO5kBvE81"),
            elevenlabs_model=el_cfg.get("model_id", "eleven_multilingual_v2"),
            elevenlabs_voice_settings=el_cfg.get("voice_settings"),
        )
    except Exception as e:
        console.print(f"[bold red]Failed to initialize AudioMaker: {e}[/bold red]")
        return None

    timestamp_str = os.path.basename(target_dir)
    output_filename = f"briefing_audio_{timestamp_str[:13]}.wav"
    output_path = os.path.join(target_dir, output_filename)

    console.print("[dim]Synthesizing audio — this may take a minute...[/dim]")

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(_STAGE_TIMEOUT_SECONDS)
    try:
        result_path = maker.generate_audio(radio_script, output_path)
    except _StageTimeout:
        console.print("[bold red]Audio synthesis timed out after 15 minutes.[/bold red]")
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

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
