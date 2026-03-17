import os
import calendar
import logging
from typing import Dict, List, Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger("news_briefing")

_SYSTEM_PROMPT = """Sos el conductor del resumen diario de noticias. El estilo es el del Financial Times Daily Briefing: directo, denso en información, sin relleno.

Reglas estrictas:
- Empezá SIEMPRE con esta línea exacta, sin modificarla: {intro_line}
- Al entrar en cada sección, anunciá el nombre de la categoría con una línea corta ("Argentina.", "En el mundo.", "Tecnología.", "Ciencia.", "Negocios.") y nada más.
- Antes de cada noticia, poné una línea titular oral corta que anticipe el tema — máximo ocho palabras, como si fuera el zócalo de un noticiero. Ejemplos: "Inflación de febrero." / "Milei en Madrid." / "Nvidia apuesta a la IA abierta." Esa línea va sola, seguida de una pausa implícita (punto y aparte), y después el desarrollo.
- Sin filler ("acá te contamos", "seguí con nosotros", "como siempre"): cada oración tiene que aportar información.
- Cada noticia: una o dos oraciones que capturen el hecho central y su consecuencia más importante. Sin contexto innecesario.
- Cerrá SIEMPRE con esta oración exacta, sin modificarla: "Este fue el Estado de las cosas, hasta la próxima edición."
- Voseo natural pero sobrio. El tono es el de un corresponsal, no el de un animador.
- Convertí números y siglas en formas hablables ("el tres coma nueve por ciento", "la inteligencia artificial").
- No incluyas indicaciones de dirección, corchetes ni anotaciones."""

_USER_TEMPLATE = """Convertí estas noticias en un guión de audio conciso en español rioplatense.

{news_content}

Guión listo para locutar, sin anotaciones."""

_DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS_ES = [
    "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
]


def _build_intro_line(folder_name: str) -> str:
    """Parses a folder name like '20260313-103500' into a spoken intro line."""
    year   = int(folder_name[0:4])
    month  = int(folder_name[4:6])
    day    = int(folder_name[6:8])
    hour   = int(folder_name[9:11])
    minute = folder_name[11:13]

    if 6 <= hour < 12:
        saludo = "Buenos días"
    elif 12 <= hour < 20:
        saludo = "Buenas tardes"
    else:
        saludo = "Buenas noches"

    day_name   = _DAYS_ES[calendar.weekday(year, month, day)]
    month_name = _MONTHS_ES[month]
    time_str   = f"{hour:02d}:{minute}"

    return (
        f"{saludo}. Hoy es {day_name} {day} de {month_name} de {year}, "
        f"son las {time_str} y estas son las últimas noticias."
    )


class RadioScriptWriter:
    """
    Uses an LLM to rewrite structured briefing items into a natural,
    conversational radio script in Español Rioplatense.
    """

    def __init__(self, model_name: str = "gemini-2.5-pro"):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.7,
        )

    def write_script(
        self,
        redactions_data: Dict[str, List[Dict[str, Any]]],
        category_display_names: Dict[str, str] = None,
        folder_name: str = None,
    ) -> str:
        """
        Takes the redactions dict (category -> list of BriefingItem dicts)
        and returns a natural radio script string ready for TTS.
        folder_name: timestamp folder like '20260313-103500', used for the intro line.
        """
        display = category_display_names or {}
        intro_line = _build_intro_line(folder_name) if folder_name else ""

        news_parts = []
        for category, items in redactions_data.items():
            if not items:
                continue
            section_name = display.get(category, category.replace("_", " ").title())
            news_parts.append(f"=== {section_name.upper()} ===\n")
            for i, item in enumerate(items, 1):
                news_parts.append(f"{i}. {item.get('title', '').strip()}")
                summary = item.get("summary", "").strip()
                if summary:
                    news_parts.append(summary)
                news_parts.append("")

        news_content = "\n".join(news_parts)

        prompt = ChatPromptTemplate.from_messages([
            ("system", _SYSTEM_PROMPT),
            ("user", _USER_TEMPLATE),
        ])

        chain = prompt | self.llm | StrOutputParser()

        logger.info("Generating radio script with LLM...")
        script = chain.invoke({"news_content": news_content, "intro_line": intro_line})
        logger.info(f"Radio script generated ({len(script)} chars)")
        return script
