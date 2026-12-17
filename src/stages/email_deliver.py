import argparse
import calendar
import os
import smtplib
import logging
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel

logger = logging.getLogger("news_briefing")


def _mask_email(address: str) -> str:
    """Mask an email address for logs (e.g. ``ab***@example.com``)."""
    local, sep, domain = (address or "").partition("@")
    if not sep:
        return "***"
    return f"{local[:2]}***@{domain}"
console = Console()

_DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS_ES = [
    "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
]


def _subject_date(folder_name: str) -> str:
    """Returns e.g. 'Viernes 13 de marzo de 2026' from '20260313-103500'."""
    year  = int(folder_name[0:4])
    month = int(folder_name[4:6])
    day   = int(folder_name[6:8])
    weekday = calendar.weekday(year, month, day)
    return f"{_DAYS_ES[weekday].capitalize()} {day} de {_MONTHS_ES[month]} de {year}"


def _get_latest_harvest_dir() -> str | None:
    base = "workspace/raw_news"
    if not os.path.exists(base):
        return None
    dirs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    return dirs[0] if dirs else None


def run_email_deliver(target_dir: str = None) -> str | None:
    """
    Sends the PDF briefing and MP3 audio as email attachments via Gmail SMTP.
    Requires env vars: GMAIL_SENDER, GMAIL_APP_PASSWORD, GMAIL_RECIPIENT.
    Returns the recipient address on success, None on failure.
    """
    load_dotenv()

    if not target_dir:
        target_dir = _get_latest_harvest_dir()
        if not target_dir:
            console.print("[bold red]No harvest directory found![/bold red]")
            return None

    sender    = os.getenv("GMAIL_SENDER")
    password  = os.getenv("GMAIL_APP_PASSWORD")
    recipient = os.getenv("GMAIL_RECIPIENT")

    if not all([sender, password, recipient]):
        console.print(
            "[bold red]Missing env vars: GMAIL_SENDER, GMAIL_APP_PASSWORD, GMAIL_RECIPIENT[/bold red]"
        )
        return None

    console.rule("[bold cyan]Step 7: Delivering briefing by email[/bold cyan]")

    # Locate PDF and MP3 — try the expected filenames first, fall back to scanning
    folder_name = os.path.basename(target_dir)
    ts = folder_name[:13]
    pdf_path = os.path.join(target_dir, f"briefing_{ts}.pdf")
    mp3_path = os.path.join(target_dir, f"briefing_audio_{ts}.mp3")

    if not os.path.exists(pdf_path):
        pdfs = [f for f in os.listdir(target_dir) if f.endswith(".pdf")]
        pdf_path = os.path.join(target_dir, pdfs[0]) if pdfs else None

    if not os.path.exists(mp3_path):
        audio_files = [f for f in os.listdir(target_dir) if f.endswith(".mp3") or f.endswith(".wav")]
        audio_files.sort(key=lambda f: (0 if f.endswith(".mp3") else 1))  # prefer MP3
        mp3_path = os.path.join(target_dir, audio_files[0]) if audio_files else None

    if not pdf_path or not mp3_path:
        console.print("[bold red]Could not find PDF or MP3 to attach.[/bold red]")
        return None

    # Build email
    subject_date = _subject_date(folder_name)
    msg = MIMEMultipart()
    msg["From"]    = sender
    msg["To"]      = recipient
    msg["Subject"] = f"El estado de las cosas — {subject_date}"

    msg.attach(MIMEText(
        "Adjunto encontrás el resumen de hoy en PDF y el audio en MP3.",
        "plain",
        "utf-8",
    ))

    for path in [pdf_path, mp3_path]:
        with open(path, "rb") as f:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(f.read())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", f'attachment; filename="{os.path.basename(path)}"')
        msg.attach(part)

    # Send via Gmail SMTP SSL
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.sendmail(sender, recipient, msg.as_string())
        console.print(Panel(
            f"[bold green]Briefing sent![/bold green]\nTo: [blue]{_mask_email(recipient)}[/blue]",
            title="Deliver"
        ))
        return recipient
    except Exception as e:
        console.print(f"[bold red]Failed to send email: {e}[/bold red]")
        return None


def send_failure_notification(stage: str, error: str) -> bool:
    """Sends a plain-text email notifying that the pipeline failed at a given stage.

    Returns True on success, False on failure.
    """
    load_dotenv()
    sender    = os.getenv("GMAIL_SENDER")
    password  = os.getenv("GMAIL_APP_PASSWORD")
    recipient = os.getenv("GMAIL_RECIPIENT")

    if not all([sender, password, recipient]):
        console.print("[bold red]Cannot send failure notification: missing GMAIL_* env vars.[/bold red]")
        return False

    from datetime import date
    today = date.today()
    subject_date = f"{_DAYS_ES[today.weekday()].capitalize()} {today.day} de {_MONTHS_ES[today.month]} de {today.year}"

    msg = MIMEMultipart()
    msg["From"]    = sender
    msg["To"]      = recipient
    msg["Subject"] = f"⚠️ El estado de las cosas — falla en el pipeline ({subject_date})"

    body = (
        f"El pipeline del {subject_date} falló en la etapa: {stage}\n\n"
        f"Error:\n{error}\n\n"
        "No se generó el briefing de hoy."
    )
    msg.attach(MIMEText(body, "plain", "utf-8"))

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.sendmail(sender, recipient, msg.as_string())
        console.print(f"[bold yellow]Failure notification sent to {_mask_email(recipient)}.[/bold yellow]")
        return True
    except Exception as e:
        console.print(f"[bold red]Could not send failure notification: {e}[/bold red]")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the email_deliver stage directly.")
    parser.add_argument("--dir", help="Path to raw_news directory (default: latest)")
    args = parser.parse_args()
    run_email_deliver(args.dir)
