import argparse
import calendar
import os
import shutil
import subprocess
import tempfile
import logging
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel

logger = logging.getLogger("news_briefing")
console = Console()

_PAGES_REPO = "github.com/ignacio-mts/estado-de-las-cosas.git"
_DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS_ES = [
    "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
]


def _get_latest_harvest_dir() -> str | None:
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None


def _human_date(folder_name: str) -> str:
    """Returns e.g. 'Martes 17 de marzo de 2026' from '20260317-093446'."""
    year  = int(folder_name[0:4])
    month = int(folder_name[4:6])
    day   = int(folder_name[6:8])
    weekday = calendar.weekday(year, month, day)
    return f"{_DAYS_ES[weekday].capitalize()} {day} de {_MONTHS_ES[month]} de {year}"


def _iso_date(folder_name: str) -> str:
    """Returns 'YYYY-MM-DD' from folder name."""
    return f"{folder_name[0:4]}-{folder_name[4:6]}-{folder_name[6:8]}"


def _generate_index(editions: list[dict]) -> str:
    """Generates the full index.html from a list of edition dicts."""
    rows = ""
    for ed in editions:
        rows += f"""
        <tr>
          <td>{ed['human_date']}</td>
          <td><a href="{ed['pdf']}">📄 Descargar PDF</a></td>
          <td><a href="{ed['mp3']}">🎙️ Escuchar MP3</a></td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>El Estado de las Cosas</title>
  <style>
    body {{
      font-family: Georgia, serif;
      max-width: 720px;
      margin: 60px auto;
      padding: 0 24px;
      color: #1a1a1a;
      background: #fafafa;
    }}
    h1 {{ font-size: 2rem; margin-bottom: 4px; }}
    p.subtitle {{ color: #555; margin-top: 0; margin-bottom: 40px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{ text-align: left; border-bottom: 2px solid #1a1a1a; padding: 8px 0; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    td {{ padding: 12px 0; border-bottom: 1px solid #ddd; vertical-align: middle; }}
    td:first-child {{ width: 55%; }}
    a {{ color: #1a1a1a; text-decoration: none; border-bottom: 1px solid #aaa; }}
    a:hover {{ border-bottom-color: #1a1a1a; }}
  </style>
</head>
<body>
  <h1>El Estado de las Cosas</h1>
  <p class="subtitle">Resumen diario de noticias — ediciones anteriores</p>
  <table>
    <thead>
      <tr>
        <th>Edición</th>
        <th>PDF</th>
        <th>Audio</th>
      </tr>
    </thead>
    <tbody>{rows}
    </tbody>
  </table>
</body>
</html>
"""


def run_publish_web(target_dir: str = None) -> str | None:
    """
    Pushes the PDF and MP3 to the public GitHub Pages repo (estado-de-las-cosas)
    and regenerates index.html.
    Requires env var: PAGES_PAT (GitHub personal access token with repo scope).
    """
    load_dotenv()

    if not target_dir:
        target_dir = _get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None

    pat = os.getenv("PAGES_PAT")
    if not pat:
        console.print("[bold red]Missing env var: PAGES_PAT[/bold red]")
        return None

    folder_name = os.path.basename(target_dir)
    ts = folder_name[:13]
    iso = _iso_date(folder_name)

    pdf_src = os.path.join(target_dir, f"briefing_{ts}.pdf")
    mp3_src = os.path.join(target_dir, f"briefing_audio_{ts}.mp3")

    if not os.path.exists(pdf_src):
        pdfs = [f for f in os.listdir(target_dir) if f.endswith(".pdf")]
        pdf_src = os.path.join(target_dir, pdfs[0]) if pdfs else None
    if not os.path.exists(mp3_src):
        mp3s = [f for f in os.listdir(target_dir) if f.endswith(".mp3")]
        mp3_src = os.path.join(target_dir, mp3s[0]) if mp3s else None

    if not pdf_src or not mp3_src:
        console.print("[bold red]Could not find PDF or MP3 to publish.[/bold red]")
        return None

    console.rule("[bold cyan]Step 7b: Publishing to GitHub Pages[/bold cyan]")

    pdf_dest_name = f"briefing_{iso}.pdf"
    mp3_dest_name = f"briefing_audio_{iso}.mp3"

    tmpdir = tempfile.mkdtemp()
    try:
        repo_url = f"https://x-access-token:{pat}@{_PAGES_REPO}"
        subprocess.run(["git", "clone", "--depth=1", repo_url, tmpdir], check=True, capture_output=True)

        shutil.copy(pdf_src, os.path.join(tmpdir, pdf_dest_name))
        shutil.copy(mp3_src, os.path.join(tmpdir, mp3_dest_name))

        # Build editions list: scan existing PDFs + add today's
        existing_pdfs = sorted(
            [f for f in os.listdir(tmpdir) if f.startswith("briefing_") and f.endswith(".pdf")],
            reverse=True,
        )
        editions = []
        for pdf_file in existing_pdfs:
            date_part = pdf_file.replace("briefing_", "").replace(".pdf", "")  # YYYY-MM-DD
            try:
                y, m, d = int(date_part[:4]), int(date_part[5:7]), int(date_part[8:10])
                weekday = calendar.weekday(y, m, d)
                human = f"{_DAYS_ES[weekday].capitalize()} {d} de {_MONTHS_ES[m]} de {y}"
            except Exception:
                human = date_part
            mp3_file = f"briefing_audio_{date_part}.mp3"
            editions.append({"human_date": human, "pdf": pdf_file, "mp3": mp3_file})

        index_path = os.path.join(tmpdir, "index.html")
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(_generate_index(editions))

        subprocess.run(["git", "config", "user.email", "actions@github.com"], cwd=tmpdir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "GitHub Actions"], cwd=tmpdir, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=tmpdir, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", f"briefing {iso}"],
            cwd=tmpdir, check=True, capture_output=True,
        )
        subprocess.run(["git", "push"], cwd=tmpdir, check=True, capture_output=True)

        pages_url = f"https://ignacio-mts.github.io/estado-de-las-cosas/"
        console.print(Panel(
            f"[bold green]Published to GitHub Pages![/bold green]\n"
            f"URL: [blue]{pages_url}[/blue]",
            title="Publish Web"
        ))
        return pages_url

    except subprocess.CalledProcessError as e:
        console.print(f"[bold red]Failed to publish to GitHub Pages: {e.stderr.decode() if e.stderr else e}[/bold red]")
        return None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the publish_web stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    run_publish_web(args.dir)
