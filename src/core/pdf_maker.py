import base64
import calendar
import logging
import os
from datetime import datetime
from typing import List, Dict
from jinja2 import Environment, BaseLoader
from weasyprint import HTML
from src.core.daily_quote import DailyQuote
from src.core.llm_editor import BriefingItem
from src.core.weather import WeatherForecast, _day_label

_LOGO_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "logo.png")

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

        .logo {
            height: 90pt;
            width: auto;
            display: block;
            margin: 0 auto 14pt;
        }

        .tagline {
            font-size: 8.5pt;
            color: #888;
            margin: 0 0 6pt 0;
            letter-spacing: 0.04em;
            font-style: italic;
        }

        .subtitle {
            font-size: 9.5pt;
            color: #444;
            margin: 0;
            letter-spacing: 0.04em;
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

        .weather {
            margin: 0 0 2em 0;
            padding: 0;
            border: 0.5pt solid #dcdcdc;
            border-radius: 4pt;
            background-color: #fafafa;
            color: #333;
        }

        .weather .weather-label {
            font-size: 7pt;
            font-weight: normal;
            letter-spacing: 0.26em;
            text-transform: uppercase;
            color: #888;
            margin: 0;
            padding: 0.7em 1.1em;
            border-bottom: 0.5pt solid #ececec;
        }

        /* Today: big temperature on the left, condition + rain on the right. */
        .weather .weather-today {
            display: table;
            width: 100%;
            padding: 0.75em 1.1em;
            box-sizing: border-box;
        }

        .weather .wt-left {
            display: table-cell;
            vertical-align: middle;
            white-space: nowrap;
        }

        .weather .wt-temp {
            font-size: 20pt;
            font-weight: bold;
            color: #111;
            line-height: 1;
        }

        .weather .wt-min {
            font-size: 11pt;
            font-weight: normal;
            color: #999;
        }

        .weather .wt-right {
            display: table-cell;
            vertical-align: middle;
            text-align: right;
        }

        .weather .wt-cond {
            display: block;
            font-size: 10pt;
            color: #222;
            text-transform: capitalize;
        }

        .weather .wt-rain {
            display: block;
            font-size: 8pt;
            color: #888;
        }

        /* Upcoming days: three equal, separated columns. */
        .weather .weather-upcoming {
            display: table;
            table-layout: fixed;
            width: 100%;
            border-top: 0.5pt solid #ececec;
        }

        .weather .wu-day {
            display: table-cell;
            width: 33.33%;
            text-align: center;
            padding: 0.7em 0.4em;
            border-left: 0.5pt solid #ececec;
            vertical-align: top;
        }

        .weather .wu-day.first {
            border-left: none;
        }

        .weather .wu-name {
            font-size: 7pt;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #999;
            margin: 0 0 0.35em 0;
        }

        .weather .wu-temp {
            font-size: 10pt;
            font-weight: bold;
            color: #222;
            margin: 0 0 0.2em 0;
        }

        .weather .wu-temp .wu-min {
            font-weight: normal;
            color: #999;
        }

        .weather .wu-cond {
            font-size: 7.5pt;
            color: #555;
            text-transform: capitalize;
            margin: 0 0 0.15em 0;
        }

        .weather .wu-rain {
            font-size: 7pt;
            color: #999;
            margin: 0;
        }

        .daily-quote {
            margin-top: 2.6em;
            padding-top: 1.2em;
            border-top: 0.5pt solid #ccc;
        }

        .daily-quote .quote-text {
            font-size: 11.5pt;
            font-style: italic;
            color: #111;
            margin: 0 0 0.45em 0;
            line-height: 1.5;
        }

        .daily-quote .quote-author {
            font-size: 9pt;
            color: #555;
            margin: 0;
            letter-spacing: 0.03em;
        }
    </style>
</head>
<body>
    <div class="header">
        {% if logo_data_uri %}<img class="logo" src="{{ logo_data_uri }}">{% endif %}
        <p class="title">El estado de las cosas</p>
        <p class="tagline">Resumen diario de noticias, sin bait, recopiladas y redactadas con IA.</p>
        <p class="subtitle">{{ date_str }}</p>
    </div>

    {% if weather %}
    <div class="weather">
        <p class="weather-label">Clima · {{ weather.location_name }}</p>
        <div class="weather-today">
            <div class="wt-left">
                <span class="wt-temp">{{ "%.0f"|format(weather.today.temp_max) }}°<span class="wt-min"> / {{ "%.0f"|format(weather.today.temp_min) }}°C</span></span>
            </div>
            <div class="wt-right">
                <span class="wt-cond">{{ weather.today.condition }}</span>
                <span class="wt-rain">lluvia {{ weather.today.precip_prob }}%</span>
            </div>
        </div>
        {% if weather.upcoming %}
        <div class="weather-upcoming">
        {% for day in weather.upcoming %}
            <div class="wu-day{% if loop.first %} first{% endif %}">
                <p class="wu-name">{{ day.label }}</p>
                <p class="wu-temp">{{ "%.0f"|format(day.temp_max) }}°<span class="wu-min"> / {{ "%.0f"|format(day.temp_min) }}°</span></p>
                <p class="wu-cond">{{ day.condition }}</p>
                <p class="wu-rain">lluvia {{ day.precip_prob }}%</p>
            </div>
        {% endfor %}
        </div>
        {% endif %}
    </div>
    {% endif %}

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

    {% if daily_quote %}
    <div class="daily-quote">
        <h2>Frase del día</h2>
        <p class="quote-text">«{{ daily_quote.text }}»</p>
        <p class="quote-author">{{ daily_quote.author }}</p>
    </div>
    {% endif %}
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
        weather: WeatherForecast | None = None,
        daily_quote: DailyQuote | None = None,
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

        logo_data_uri = None
        logo_abs = os.path.abspath(_LOGO_PATH)
        if os.path.exists(logo_abs):
            with open(logo_abs, "rb") as f:
                logo_b64 = base64.b64encode(f.read()).decode()
            logo_data_uri = f"data:image/png;base64,{logo_b64}"

        weather_view = None
        if weather is not None:
            weather_view = {
                "location_name": weather.location_name,
                "today": {
                    "temp_max": weather.today.temp_max,
                    "temp_min": weather.today.temp_min,
                    "condition": weather.today.condition,
                    "precip_prob": weather.today.precip_prob,
                },
                "upcoming": [
                    {
                        "label": _day_label(d.date).capitalize(),
                        "temp_max": d.temp_max,
                        "temp_min": d.temp_min,
                        "condition": d.condition,
                        "precip_prob": d.precip_prob,
                    }
                    for d in weather.upcoming[:3]
                ],
            }

        env = Environment(loader=BaseLoader())
        template = env.from_string(BRIEFING_TEMPLATE)

        html_str = template.render(
            date_str=date_str,
            footer_date=footer_date,
            content=content_map,
            category_names=_CATEGORY_NAMES,
            logo_data_uri=logo_data_uri,
            weather=weather_view,
            daily_quote=daily_quote,
        )

        try:
            HTML(string=html_str).write_pdf(output_path)
            logger.info("PDF generation successful.")
            return True
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            return False
