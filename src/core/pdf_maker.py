import calendar
import logging
from datetime import datetime
from typing import List, Dict
from jinja2 import Environment, BaseLoader
from weasyprint import HTML
from src.core.llm_editor import BriefingItem

logger = logging.getLogger("news_briefing")

_DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS_ES = [
    "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
]

_CATEGORY_NAMES = {
    "argentina":  "Argentina",
    "world_news": "Mundo",
    "technology": "Tecnología",
    "science":    "Ciencia",
    "business":   "Negocios",
}

BRIEFING_TEMPLATE = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <style>
        @page {
            margin: 2.5cm 3cm 3cm 3cm;
            @bottom-center {
                content: "El estado de las cosas  ·  {{ footer_date }}";
                font-family: Georgia, "Times New Roman", serif;
                font-size: 7.5pt;
                color: #aaa;
                border-top: 0.5pt solid #ddd;
                padding-top: 5pt;
            }
        }

        body {
            font-family: Georgia, "Times New Roman", serif;
            color: #111;
            line-height: 1.75;
            font-size: 10.5pt;
        }

        .header {
            text-align: center;
            margin-bottom: 2.5em;
            padding-bottom: 1.8em;
            border-bottom: 1pt solid #111;
        }

        .title {
            font-size: 26pt;
            font-weight: bold;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin: 0 0 0.4em 0;
            color: #000;
            line-height: 1.2;
        }

        .subtitle {
            font-size: 9.5pt;
            color: #666;
            margin: 0;
            letter-spacing: 0.04em;
            font-style: italic;
        }

        .category-section {
            margin-top: 2.2em;
        }

        h2 {
            font-size: 7.5pt;
            font-weight: normal;
            letter-spacing: 0.28em;
            text-transform: uppercase;
            color: #777;
            border-bottom: 0.5pt solid #ccc;
            padding-bottom: 5pt;
            margin: 0 0 1.2em 0;
        }

        .story {
            margin-bottom: 1.6em;
            padding-bottom: 1.4em;
            border-bottom: 0.5pt solid #e8e8e8;
        }

        .story:last-child {
            border-bottom: none;
        }

        h3 {
            font-size: 11pt;
            font-weight: bold;
            color: #000;
            margin: 0 0 0.45em 0;
            line-height: 1.35;
        }

        .summary p {
            margin: 0 0 0.5em 0;
            text-align: justify;
            hyphens: auto;
        }

        .summary p:last-child {
            margin-bottom: 0;
        }

        .sources {
            font-size: 7.5pt;
            color: #aaa;
            margin-top: 0.6em;
            font-style: italic;
        }

        .sources a {
            color: #aaa;
            text-decoration: none;
        }
    </style>
</head>
<body>
    <div class="header">
        <p class="title">El estado de las cosas</p>
        <p class="subtitle">{{ date_str }}</p>
    </div>

    {% for category, stories in content.items() %}
    {% if stories %}
    <div class="category-section">
        <h2>{{ category_names.get(category, category | replace("_", " ") | title) }}</h2>

        {% for story in stories %}
        <div class="story">
            <h3>{{ story.title }}</h3>
            <div class="summary">
                {% for para in story.summary.split('\n') %}
                {% if para.strip() %}
                <p>{{ para }}</p>
                {% endif %}
                {% endfor %}
            </div>
            <div class="sources">
                {% for i in range(story.sources|length) %}
                    <a href="{{ story.urls[i] }}">{{ story.sources[i] }}</a>{% if not loop.last %} · {% endif %}
                {% endfor %}
            </div>
        </div>
        {% endfor %}
    </div>
    {% endif %}
    {% endfor %}
</body>
</html>
"""


def _parse_date(folder_name: str) -> tuple:
    """Returns (year, month, day, hour, minute_str) from '20260313-103500'."""
    return (
        int(folder_name[0:4]),
        int(folder_name[4:6]),
        int(folder_name[6:8]),
        int(folder_name[9:11]),
        folder_name[11:13],
    )


class PDFMaker:
    def generate_pdf(
        self,
        content_map: Dict[str, List[BriefingItem]],
        output_path: str,
        folder_name: str = None,
    ) -> bool:
        """Generates a PDF from the mapped content (category -> list of stories)."""
        logger.info(f"Generating PDF at {output_path}")

        if folder_name:
            year, month, day, hour, minute = _parse_date(folder_name)
            weekday = calendar.weekday(year, month, day)
        else:
            now = datetime.now()
            year, month, day, hour = now.year, now.month, now.day, now.hour
            minute = now.strftime("%M")
            weekday = now.weekday()

        day_name    = _DAYS_ES[weekday].capitalize()
        month_name  = _MONTHS_ES[month]
        date_str    = f"{day_name} {day} de {month_name} de {year} · {hour:02d}:{minute}"
        footer_date = f"{day} de {month_name} de {year}"

        env = Environment(loader=BaseLoader())
        template = env.from_string(BRIEFING_TEMPLATE)

        html_str = template.render(
            date_str=date_str,
            footer_date=footer_date,
            content=content_map,
            category_names=_CATEGORY_NAMES,
        )

        try:
            HTML(string=html_str).write_pdf(output_path)
            logger.info("PDF generation successful.")
            return True
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            return False
