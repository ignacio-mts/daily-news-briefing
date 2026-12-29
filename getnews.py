import argparse
from concurrent.futures import ThreadPoolExecutor
from rich.console import Console
from rich.panel import Panel

from src.stages.harvest import run_harvester
from src.stages.cluster import run_cluster
from src.stages.dedup import run_dedup, save_briefing_to_history
from src.stages.select_stories import run_select
from src.stages.redact import run_redact
from src.stages.publish import run_publish
from src.stages.write_script import run_write_script
from src.stages.make_audio import run_make_audio
from src.stages.fetch_weather import run_fetch_weather
from src.stages.email_deliver import run_email_deliver, send_failure_notification

console = Console()

def main():
    parser = argparse.ArgumentParser(description="Run the entire News Briefing pipeline sequentially.")
    parser.add_argument("--dir", help="Path to raw_news directory to resume from a timestamp (skips harvest)")
    parser.add_argument("--test", action="store_true", help="Run in test mode (harvest only TN and Slashdot).")
    parser.add_argument("--strategy", type=str, default="local_embeddings", choices=["local_embeddings", "llm"], help="The clustering strategy to use.")
    args = parser.parse_args()

    console.print(Panel("[bold magenta]News Briefing Pipeline Orchestrator[/bold magenta]", title="getnews.py"))

    target_dir = args.dir

    def fail(stage: str, detail: str = ""):
        msg = f"Pipeline stopped: {stage} failed."
        console.print(f"[bold red]{msg}[/bold red]")
        send_failure_notification(stage, detail or msg)

    if not target_dir:
        # Phase 1: Harvest
        if args.test:
            target_dir = run_harvester(sources=["TN", "Slashdot"])
        else:
            target_dir = run_harvester()
        if not target_dir:
            fail("Harvest")
            return

    # Phase 2: Cluster
    try:
        cluster_output = run_cluster(target_dir, args.strategy)
    except Exception as e:
        fail("Cluster", str(e))
        return
    if not cluster_output:
        fail("Cluster")
        return

    # Phase 2.5: Dedup (compare against previous briefings)
    try:
        dedup_output = run_dedup(target_dir)
    except Exception as e:
        # Dedup is non-fatal — if it fails, we continue without filtering
        console.print(f"[bold yellow]Warning: Dedup failed ({e}) — continuing without dedup.[/bold yellow]")

    # Phase 3: Select
    select_output = run_select(target_dir)
    if not select_output:
        fail("Select")
        return

    # Phase 4: Redact
    redact_output = run_redact(target_dir)
    if not redact_output:
        fail("Redact")
        return

    # Phase 4.5: Fetch weather (non-fatal — pipeline continues without it)
    try:
        run_fetch_weather(target_dir)
    except Exception as e:
        console.print(f"[bold yellow]Warning: Weather fetch failed ({e}) — continuing without weather block.[/bold yellow]")

    # Phase 5 (parallel): Publish + Write Radio Script
    console.print(Panel(
        "[bold blue]Running Publish and Script Writing in parallel...[/bold blue]",
        title="News Briefing"
    ))
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_publish = executor.submit(run_publish, target_dir)
        future_script = executor.submit(run_write_script, target_dir)
        publish_output = future_publish.result()
        script_output = future_script.result()

    if not publish_output:
        fail("Publish")
        return
    if not script_output:
        fail("Script writing")
        return

    # Phase 6: TTS Audio
    audio_output = run_make_audio(target_dir)
    if not audio_output:
        fail("Audio generation")
        return

    # Fase 7: email. publish_web no forma parte del pipeline: una copia de
    # esta plantilla no publica en el sitio de ejemplo del autor.
    email_output = run_email_deliver(target_dir)

    if not email_output:
        console.print("[bold yellow]Warning: Email delivery failed — briefing files are in the workspace.[/bold yellow]")

    # Save today's stories to history for future dedup
    try:
        save_briefing_to_history(target_dir)
    except Exception as e:
        console.print(f"[bold yellow]Warning: Failed to save briefing history ({e}).[/bold yellow]")

    console.print("[bold green]Pipeline completed successfully![/bold green]")

if __name__ == "__main__":
    main()
