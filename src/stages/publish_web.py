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
_PAGES_BASE_URL = "https://ignacio-mts.github.io/estado-de-las-cosas"
_DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS_ES = [
    "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
]

_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: Georgia, "Times New Roman", serif;
    background: #fff;
    color: #111;
    max-width: 760px;
    margin: 0 auto;
    padding: 60px 32px 80px;
  }
  header {
    text-align: center;
    padding-bottom: 28px;
    border-bottom: 2px solid #111;
    margin-bottom: 40px;
  }
  header img {
    height: 130px;
    width: auto;
    margin-bottom: 18px;
    display: block;
    margin-left: auto;
    margin-right: auto;
  }
  header h1 {
    font-size: 2rem;
    font-weight: bold;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    margin-bottom: 10px;
  }
  header p {
    font-size: 0.95rem;
    color: #555;
    font-style: italic;
    letter-spacing: 0.03em;
  }
  table {
    width: 100%;
    border-collapse: collapse;
  }
  th {
    text-align: left;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.2em;
    font-family: Georgia, serif;
    font-weight: normal;
    border-bottom: 1.5px solid #111;
    padding: 0 0 10px;
    color: #555;
  }
  td {
    padding: 14px 0;
    border-bottom: 1px solid #ddd;
    vertical-align: middle;
    font-size: 1rem;
  }
  td:first-child { width: 55%; }
  td:not(:first-child) { font-size: 0.9rem; }
  a { color: #111; text-decoration: none; }
  a:hover { text-decoration: underline; }
  .back {
    display: inline-block;
    margin-top: 48px;
    font-size: 0.85rem;
    color: #555;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border-bottom: 1px solid #ccc;
  }
  .back:hover { border-bottom-color: #111; color: #111; }
  .edition-date {
    font-size: 1.6rem;
    font-weight: bold;
    text-align: center;
    margin-bottom: 48px;
    letter-spacing: 0.04em;
  }
  .actions {
    display: flex;
    gap: 24px;
    justify-content: center;
    flex-wrap: wrap;
  }
  .btn {
    display: inline-block;
    padding: 14px 32px;
    border: 1.5px solid #111;
    font-family: Georgia, serif;
    font-size: 0.95rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #111;
    text-decoration: none;
    transition: background 0.15s, color 0.15s;
  }
  .btn:hover { background: #111; color: #fff; text-decoration: none; }
"""

_HEADER_HTML = """  <header>
    <img src="{logo_path}" alt="El Estado de las Cosas">
    <h1>El Estado de las Cosas</h1>
    <p>Resumen diario de noticias, sin bait, recopiladas y redactadas con IA.</p>
  </header>"""


def _get_latest_harvest_dir() -> str | None:
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None


def _human_date(iso: str) -> str:
    """Returns 'Martes 17 de marzo de 2026' from 'YYYY-MM-DD'."""
    y, m, d = int(iso[:4]), int(iso[5:7]), int(iso[8:10])
    weekday = calendar.weekday(y, m, d)
    return f"{_DAYS_ES[weekday].capitalize()} {d} de {_MONTHS_ES[m]} de {y}"


def _iso_date(folder_name: str) -> str:
    return f"{folder_name[0:4]}-{folder_name[4:6]}-{folder_name[6:8]}"


def _pub_time(folder_name: str) -> str:
    """Returns 'HH:MM' from folder name like '20260317-093446'."""
    if len(folder_name) >= 13 and "-" in folder_name:
        t = folder_name.split("-")[1]
        return f"{t[0:2]}:{t[2:4]}"
    return ""


def _generate_index(editions: list[dict]) -> str:
    rows = ""
    for ed in editions:
        label = ed['human_date']
        if ed.get('time'):
            label += f"<span style='color:#888;font-size:0.85em;margin-left:10px'>{ed['time']}</span>"
        rows += f"""
      <tr>
        <td><a href="editions/{ed['iso']}.html">{label}</a></td>
        <td><a href="{ed['pdf']}">Descargar PDF</a></td>
        <td><a href="{ed['mp3']}">Escuchar MP3</a></td>
      </tr>"""

    header = _HEADER_HTML.format(logo_path="logo.png")
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>El Estado de las Cosas</title>
  <style>{_CSS}</style>
</head>
<body>
{header}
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


def _generate_edition_page(ed: dict) -> str:
    header = _HEADER_HTML.format(logo_path="../logo.png")
    edition_url = f"{_PAGES_BASE_URL}/editions/{ed['iso']}.html"
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>El Estado de las Cosas — {ed['human_date']}</title>
  <meta property="og:title" content="El Estado de las Cosas — {ed['human_date']}">
  <meta property="og:description" content="Resumen diario de noticias, sin bait, recopiladas y redactadas con IA.">
  <meta property="og:url" content="{edition_url}">
  <meta property="og:type" content="article">
  <style>{_CSS}</style>
</head>
<body>
{header}
  <p class="edition-date">{ed['human_date']}{f"<br><span style='font-size:0.55em;font-weight:normal;color:#888;letter-spacing:0.08em'>{ed['time']}</span>" if ed.get('time') else ""}</p>
  <div class="actions">
    <a class="btn" href="../{ed['pdf']}">Descargar PDF</a>
    <a class="btn" href="../{ed['mp3']}">Escuchar MP3</a>
  </div>
  <a class="back" href="../index.html">← Todas las ediciones</a>
</body>
</html>
"""


def run_publish_web(target_dir: str = None) -> str | None:
    """
    Pushes PDF, MP3, logo, and generated HTML pages to the public GitHub Pages repo.
    Requires env var: PAGES_PAT (GitHub personal access token with repo Contents write).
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
        audio_files = [f for f in os.listdir(target_dir) if f.endswith(".mp3") or f.endswith(".wav")]
        audio_files.sort(key=lambda f: (0 if f.endswith(".mp3") else 1))  # prefer MP3
        mp3_src = os.path.join(target_dir, audio_files[0]) if audio_files else None

    if not pdf_src or not mp3_src:
        console.print("[bold red]Could not find PDF or MP3 to publish.[/bold red]")
        return None

    console.rule("[bold cyan]Step 7b: Publishing to GitHub Pages[/bold cyan]")

    pdf_dest_name = f"briefing_{iso}.pdf"
    mp3_dest_name = f"briefing_audio_{iso}.mp3"

    # Logo path in the news-briefing project
    logo_src = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "logo.png")
    logo_src = os.path.abspath(logo_src)

    tmpdir = tempfile.mkdtemp()
    try:
        repo_url = f"https://x-access-token:{pat}@{_PAGES_REPO}"
        subprocess.run(["git", "clone", "--depth=1", repo_url, tmpdir], check=True, capture_output=True)

        # Copy assets
        shutil.copy(pdf_src, os.path.join(tmpdir, pdf_dest_name))
        shutil.copy(mp3_src, os.path.join(tmpdir, mp3_dest_name))
        if os.path.exists(logo_src):
            shutil.copy(logo_src, os.path.join(tmpdir, "logo.png"))

        # Build editions list from existing PDFs
        existing_pdfs = sorted(
            [f for f in os.listdir(tmpdir) if f.startswith("briefing_") and f.endswith(".pdf")],
            reverse=True,
        )
        editions = []
        for pdf_file in existing_pdfs:
            ed_iso = pdf_file.replace("briefing_", "").replace(".pdf", "")
            editions.append({
                "iso": ed_iso,
                "human_date": _human_date(ed_iso),
                "time": _pub_time(folder_name) if ed_iso == iso else "",
                "pdf": pdf_file,
                "mp3": f"briefing_audio_{ed_iso}.mp3",
            })

        # Generate index.html
        with open(os.path.join(tmpdir, "index.html"), "w", encoding="utf-8") as f:
            f.write(_generate_index(editions))

        # Generate edition subpages
        editions_dir = os.path.join(tmpdir, "editions")
        os.makedirs(editions_dir, exist_ok=True)
        for ed in editions:
            page_path = os.path.join(editions_dir, f"{ed['iso']}.html")
            with open(page_path, "w", encoding="utf-8") as f:
                f.write(_generate_edition_page(ed))

        subprocess.run(["git", "config", "user.email", "actions@github.com"], cwd=tmpdir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "GitHub Actions"], cwd=tmpdir, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=tmpdir, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", f"briefing {iso}"], cwd=tmpdir, check=True, capture_output=True)
        subprocess.run(["git", "push"], cwd=tmpdir, check=True, capture_output=True)

        edition_url = f"{_PAGES_BASE_URL}/editions/{iso}.html"
        console.print(Panel(
            f"[bold green]Published to GitHub Pages![/bold green]\n"
            f"Index: [blue]{_PAGES_BASE_URL}/[/blue]\n"
            f"Edition: [blue]{edition_url}[/blue]",
            title="Publish Web"
        ))
        return edition_url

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
