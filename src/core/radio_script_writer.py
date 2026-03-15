import os
import logging
from typing import Dict, List, Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger("news_briefing")

_SYSTEM_PROMPT = """Sos el conductor del resumen diario de noticias. El estilo es el del Financial Times Daily Briefing: directo, denso en información, sin relleno.

Reglas estrictas:
- Sin frases de bienvenida elaboradas. Arrancá directo con la primera noticia.
- Sin frases de cierre largas. Una sola oración final, seca y concisa.
- Sin filler ("acá te contamos", "seguí con nosotros", "como siempre"): cada oración tiene que aportar información.
- Una transición mínima entre secciones ("En el mundo...", "En tecnología...", "En economía...") y nada más.
- Cada noticia: una o dos oraciones que capturen el hecho central y su consecuencia más importante. Sin contexto innecesario.
- Voseo natural pero sobrio. El tono es el de un corresponsal, no el de un animador.
- Convertí números y siglas en formas hablables ("el tres coma nueve por ciento", "la inteligencia artificial").
- No incluyas indicaciones de dirección, corchetes ni anotaciones."""

_USER_TEMPLATE = """Convertí estas noticias en un guión de audio conciso en español rioplatense.

{news_content}

Guión listo para locutar, sin anotaciones."""


class RadioScriptWriter:
    """
    Uses an LLM to rewrite structured briefing items into a natural,
    conversational radio script in Español Rioplatense.
    """

    def __init__(self, model_name: str = "gemini-2.5-flash"):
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
    ) -> str:
        """
        Takes the redactions dict (category -> list of BriefingItem dicts)
        and returns a natural radio script string ready for TTS.
        """
        display = category_display_names or {}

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
        script = chain.invoke({"news_content": news_content})
        logger.info(f"Radio script generated ({len(script)} chars)")
        return script
