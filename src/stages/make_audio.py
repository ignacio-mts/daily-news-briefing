import argparse
import os
import json
import logging
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel

from src.core.audio_maker import AudioMaker

logger = logging.getLogger("news_briefing")
console = Console()

def get_latest_harvest_dir():
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None

def clean_text_for_speech(text: str) -> str:
    """
    Cleans up the markdown redaction text so it sounds better when spoken by TTS.
    - Removes markdown headers (e.g. ##, ###)
    - Removes bold/italic markers (*, **)
    - Fixes tricky characters.
    """
    if not text:
        return ""
    
    # Remove markdown asterisks
    text = text.replace("**", "").replace("*", "")
    
    # Remove markdown headers but keep the text
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        if line.startswith("#"):
            line = line.lstrip("#").strip()
        cleaned_lines.append(line)
        
    return "\n".join(cleaned_lines)

def run_make_audio(target_dir: str = None):
    """
    Runs the make_audio stage specifically.
    """
    load_dotenv()
    
    if not target_dir:
        target_dir = get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None
    
    console.print(Panel(f"[bold blue]Starting Audio Generation Stage[/bold blue]\nTarget: [yellow]{target_dir}[/yellow]", title="News Briefing"))
    
    # Load redactions
    redactions_file = os.path.join(target_dir, "redactions.json")
    if not os.path.exists(redactions_file):
        console.print("[bold red]Missing redactions.json file[/bold red]")
        console.print("Please run the redact stage first.")
        return None
        
    try:
        with open(redactions_file, "r") as f:
            redactions_data = json.load(f)
    except Exception as e:
        console.print(f"[bold red]Failed to load redactions.json: {e}[/bold red]")
        return None
        
    # Read the text and formulate the script
    script_parts = []
    script_parts.append("Bienvenidos al resumen de noticias de hoy.")
    
    for category, items in redactions_data.items():
        if not items:
            continue
            
        script_parts.append(f"\nNoticias de {category}.\n")
        
        for item in items:
            title = item.get("title", "")
            summary = item.get("summary", "")
            
            if title:
                script_parts.append(clean_text_for_speech(title))
                script_parts.append(".\n")
            if summary:
                script_parts.append(clean_text_for_speech(summary))
                script_parts.append("\n.\n") # A small pause/break
                
    script_parts.append("\nEso es todo por ahora. ¡Hasta la próxima!")
    
    full_script = "\n".join(script_parts)
    
    # Generate the Audio
    console.rule("[bold cyan]Step 6: Generating Audio (Kokoro TTS)[/bold cyan]")
    
    # Initialize the TTS maker
    # 'e' connects to the Spanish text processing logic.
    # 'ef_dora' seems to be one of the default Spanish voices, although Kokoro has 'es_ar' specific voices in some forks, 
    # v0.19 default weights repository uses 'ef_dora' (ES Female) or 'em_alex' (ES Male), 'em_santa' (ES Male).
    # Since we want Rioplatense, the exact HF repo for Kokoro 82M has 'es_ar' voices if we pass them, but they might need specific downloading.
    # From recent knowledge, 'ef_dora' works universally for Spanish out-of-the-box, but we will default it and test.
    # The user asked specifically for Argentine/Rioplatense so let's try 'ef_dora' as it may adapt, or 'em_alex'.
    # Note: Kokoro's native Argentine voice is usually called 'es_arg_*' or something similar. 
    # For this iteration, we use 'ef_dora' first to ensure pipeline functionality.
    try:
        maker = AudioMaker(lang_code='e', voice='ef_dora')
    except Exception as e:
        console.print(f"[bold red]Failed to initialize AudioMaker: {e}[/bold red]")
        return None
        
    timestamp_str = os.path.basename(target_dir) # YYYYMMDD-HHMMSS
    ts_formatted = timestamp_str[:13] 
    output_filename = f"briefing_audio_{ts_formatted}.wav"
    output_path = os.path.join(target_dir, output_filename)
    
    console.print("[dim]Generating audio track. This will heavily use the CPU/GPU and may take a few minutes...[/dim]")
    
    success = maker.generate_audio(full_script, output_path)
    
    if success:
        console.print(Panel(f"[bold green]Audio Briefing Ready![/bold green]\nPath: [blue]{output_path}[/blue]", title="Success"))
        return output_path
    else:
        console.print("[bold red]Failed to generate the audio file.[/bold red]")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the news make_audio stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    
    run_make_audio(args.dir)
