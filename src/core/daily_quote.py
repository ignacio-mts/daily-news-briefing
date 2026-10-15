"""Curated 'frase del día' for the closing of the briefing.

Quotes are a fixed, sourced list in this module. Nothing here asks an LLM
to invent a line. History of which quote aired on which briefing date is a
JSONL file, same idea as ``workspace/briefing_history.jsonl``: pruned on
write, cached in CI, and kept on the Docker volume via ``./workspace``.

A quote used on date D stays ineligible through D+60 (it may return on
D+61). The same calendar day replays the quote already recorded, unless
that line is moderation-sensitive: those stay in the catalog for
attribution but are never aired, so a rerun picks another.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Callable, Iterable, Sequence
from zoneinfo import ZoneInfo

logger = logging.getLogger("news_briefing")

QUOTE_HISTORY_PATH = "workspace/quote_history.jsonl"
QUOTE_REUSE_WINDOW_DAYS = 60
# Legacy lead-in. Kept so a model-written close can still be stripped.
# It is not sent to TTS on its own: OpenRouter flags that standalone chunk
# as PROHIBITED_CONTENT and the quotation is dropped with it.
QUOTE_INTRO = "Para cerrar, la frase del día:"
_BRIEFING_TZ = ZoneInfo("America/Argentina/Buenos_Aires")

# The blocked line, with or without a trailing colon, and nothing after it.
_LEGACY_INTRO_LINE_RE = re.compile(
    r"^para cerrar,?\s+la frase del d[ií]a\s*:?\s*$",
    re.IGNORECASE,
)
# Same lead-in when a quotation was glued on after the colon.
_LEGACY_INTRO_WITH_BODY_RE = re.compile(
    r"^para cerrar,?\s+la frase del d[ií]a\s*:\s+\S",
    re.IGNORECASE,
)
_LEGACY_INTRO_STRIP_RE = re.compile(
    r"^para cerrar,?\s+la frase del d[ií]a\s*:\s*",
    re.IGNORECASE,
)
# Primary or fallback lead-in with an author and a colon, but no quotation.
_BARE_AUTHOR_LEAD_RE = re.compile(
    r"^(?:y para terminar,?\s+una frase de|les dejo una idea de)\s+[^:«».]{1,80}:\s*$",
    re.IGNORECASE,
)
_PRIMARY_OPEN_RE = re.compile(
    r"^y para terminar,?\s+una frase de\s+\S",
    re.IGNORECASE,
)
_FALLBACK_OPEN_RE = re.compile(
    r"^les dejo una idea de\s+\S",
    re.IGNORECASE,
)
_CLOSING_WITH_AUTHOR_RE = re.compile(
    r"^(?:Y para terminar, una frase de|Les dejo una idea de)\s+(.+?):\s*(«.*»)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_QUOTATION_AND_AUTHOR_RE = re.compile(r"^(«.*»)\s+(.+)$", re.DOTALL)
_QUOTATION_ONLY_RE = re.compile(r"^(«.*»)\s*$", re.DOTALL)


@dataclass(frozen=True)
class DailyQuote:
    """A real, attributed line. ``source`` is metadata and is never spoken."""

    id: str
    text: str
    author: str
    source: str


# Short lines from philosophers, scientists, writers, and historical figures.
# Each ``source`` is the work or occasion the line comes from. Prefer a
# published wording over a popular paraphrase; do not add a line that cannot
# be tied to a real text.
QUOTES: tuple[DailyQuote, ...] = (
    DailyQuote(
        "socrates-apologia-vida",
        "Una vida sin examen no merece ser vivida.",
        "Sócrates",
        "Platón, Apología de Sócrates, 38a",
    ),
    DailyQuote(
        "epicteto-enquiridion-juicios",
        "No son las cosas las que nos perturban, sino los juicios que hacemos de ellas.",
        "Epicteto",
        "Enquiridión, 5",
    ),
    DailyQuote(
        "epicteto-enquiridion-depende",
        "Hay cosas que dependen de nosotros y otras que no.",
        "Epicteto",
        "Enquiridión, 1",
    ),
    DailyQuote(
        "marco-aurelio-venganza",
        "La mejor venganza es no parecerse a quien hizo el daño.",
        "Marco Aurelio",
        "Meditaciones, VI, 6",
    ),
    DailyQuote(
        "marco-aurelio-diez-mil",
        "No actúes como si fueras a vivir diez mil años.",
        "Marco Aurelio",
        "Meditaciones, IV, 17",
    ),
    DailyQuote(
        "marco-aurelio-retiro",
        "Retírate en ti mismo: en ninguna parte hallarás un retiro más sereno.",
        "Marco Aurelio",
        "Meditaciones, IV, 3",
    ),
    DailyQuote(
        "seneca-brevedad",
        "No es que tengamos poco tiempo, sino que perdemos mucho.",
        "Séneca",
        "De la brevedad de la vida, I",
    ),
    DailyQuote(
        "seneca-atreverse",
        "No es porque las cosas sean difíciles que no nos atrevemos; es porque no nos atrevemos que son difíciles.",
        "Séneca",
        "Cartas a Lucilio, 104",
    ),
    DailyQuote(
        "seneca-ensenar",
        "Mientras enseñamos, aprendemos.",
        "Séneca",
        "Cartas a Lucilio, 7",
    ),
    DailyQuote(
        "seneca-tiempo",
        "Reclama para ti el tiempo que hasta ahora se te iba.",
        "Séneca",
        "Cartas a Lucilio, 1",
    ),
    DailyQuote(
        "heraclito-rio",
        "No es posible entrar dos veces en el mismo río.",
        "Heráclito",
        "Fragmento B91",
    ),
    DailyQuote(
        "heraclito-caracter",
        "El carácter de una persona es su destino.",
        "Heráclito",
        "Fragmento B119",
    ),
    DailyQuote(
        "aristoteles-justicia",
        "Nos hacemos justos practicando la justicia.",
        "Aristóteles",
        "Ética a Nicómaco, II, 1",
    ),
    DailyQuote(
        "confucio-aprender",
        "Aprender sin pensar es inútil; pensar sin aprender, peligroso.",
        "Confucio",
        "Analectas, II, 15",
    ),
    DailyQuote(
        "confucio-reciprocidad",
        "No impongas a los demás lo que no quieres para ti.",
        "Confucio",
        "Analectas, XV, 24",
    ),
    DailyQuote(
        "laotse-paso",
        "Un viaje de mil leguas comienza con un solo paso.",
        "Lao-Tsé",
        "Tao Te Ching, 64",
    ),
    DailyQuote(
        "dhammapada-odio",
        "El odio no se aplaca con odio; se aplaca con la ausencia de odio.",
        "Buda",
        "Dhammapada, 5",
    ),
    DailyQuote(
        "descartes-pienso",
        "Pienso, luego existo.",
        "René Descartes",
        "Discurso del método, IV",
    ),
    DailyQuote(
        "pascal-corazon",
        "El corazón tiene razones que la razón no conoce.",
        "Blaise Pascal",
        "Pensamientos",
    ),
    DailyQuote(
        "spinoza-comprender",
        "No reír, no llorar, ni detestar, sino comprender.",
        "Baruch Spinoza",
        "Tratado político, I, 4",
    ),
    DailyQuote(
        "rousseau-cadenas",
        "El hombre nace libre y en todas partes está encadenado.",
        "Jean-Jacques Rousseau",
        "El contrato social, I, 1",
    ),
    DailyQuote(
        "voltaire-jardin",
        "Hay que cultivar nuestro jardín.",
        "Voltaire",
        "Cándido, capítulo 30",
    ),
    DailyQuote(
        "horacio-sapere",
        "Atrévete a saber.",
        "Horacio",
        "Epístolas, I, 2, 40; lema que Kant retoma en ¿Qué es la Ilustración?",
    ),
    DailyQuote(
        "montesquieu-leyes",
        "Las leyes inútiles debilitan a las necesarias.",
        "Montesquieu",
        "Del espíritu de las leyes",
    ),
    DailyQuote(
        "mill-soberano",
        "Sobre su propio cuerpo y su propia mente, el individuo es soberano.",
        "John Stuart Mill",
        "Sobre la libertad, capítulo I",
    ),
    DailyQuote(
        "wollstonecraft-poder",
        "No quiero que las mujeres tengan poder sobre los hombres, sino sobre sí mismas.",
        "Mary Wollstonecraft",
        "Vindicación de los derechos de la mujer",
    ),
    DailyQuote(
        "nietzsche-fuerte",
        "Lo que no me mata me hace más fuerte.",
        "Friedrich Nietzsche",
        "Crepúsculo de los ídolos, Máximas y flechas, 8",
    ),
    DailyQuote(
        "nietzsche-caos",
        "Hay que tener un caos dentro de sí para dar a luz una estrella danzante.",
        "Friedrich Nietzsche",
        "Así habló Zaratustra, prólogo",
    ),
    DailyQuote(
        "camus-verano",
        "En medio del invierno aprendí que había en mí un verano invencible.",
        "Albert Camus",
        "El verano, «Retorno a Tipasa»",
    ),
    DailyQuote(
        "camus-sisifo",
        "Hay que imaginarse a Sísifo feliz.",
        "Albert Camus",
        "El mito de Sísifo",
    ),
    DailyQuote(
        "sartre-libre",
        "El hombre está condenado a ser libre.",
        "Jean-Paul Sartre",
        "El existencialismo es un humanismo",
    ),
    DailyQuote(
        "beauvoir-mujer",
        "No se nace mujer: se llega a serlo.",
        "Simone de Beauvoir",
        "El segundo sexo",
    ),
    DailyQuote(
        "weil-atencion",
        "La atención es la forma más rara y pura de la generosidad.",
        "Simone Weil",
        "Carta a Joë Bousquet, 1942",
    ),
    DailyQuote(
        "frankl-cambiarse",
        "Cuando ya no podemos cambiar una situación, se nos desafía a cambiarnos a nosotros mismos.",
        "Viktor Frankl",
        "El hombre en busca de sentido",
    ),
    DailyQuote(
        "cervantes-obras",
        "Cada uno es hijo de sus obras.",
        "Miguel de Cervantes",
        "Don Quijote de la Mancha",
    ),
    DailyQuote(
        "cervantes-lee",
        "El que lee mucho y anda mucho, ve mucho y sabe mucho.",
        "Miguel de Cervantes",
        "Don Quijote de la Mancha, II, 25",
    ),
    DailyQuote(
        "machado-camino",
        "Caminante, no hay camino: se hace camino al andar.",
        "Antonio Machado",
        "Proverbios y cantares, XXIX",
    ),
    DailyQuote(
        "borges-biblioteca",
        "Siempre imaginé que el Paraíso sería una especie de biblioteca.",
        "Jorge Luis Borges",
        "Dicho suyo, repetido en entrevistas",
    ),
    DailyQuote(
        "garcia-marquez-recuerda",
        "La vida no es la que uno vivió, sino la que uno recuerda y cómo la recuerda para contarla.",
        "Gabriel García Márquez",
        "Vivir para contarla",
    ),
    DailyQuote(
        "benedetti-rindas",
        "No te rindas, aún estás a tiempo de alcanzar y comenzar de nuevo.",
        "Mario Benedetti",
        "Poema «No te rindas»",
    ),
    DailyQuote(
        "galeano-utopia",
        "¿Para qué sirve la utopía? Para eso sirve: para caminar.",
        "Eduardo Galeano",
        "Ventana sobre la utopía",
    ),
    DailyQuote(
        "ortega-circunstancia",
        "Yo soy yo y mi circunstancia.",
        "José Ortega y Gasset",
        "Meditaciones del Quijote",
    ),
    DailyQuote(
        "sorjuana-ignoro",
        "No estudio para escribir, ni menos para enseñar, sino por ver si con estudiar ignoro menos.",
        "Sor Juana Inés de la Cruz",
        "Respuesta a Sor Filotea de la Cruz",
    ),
    DailyQuote(
        "juarez-paz",
        "Entre los individuos, como entre las naciones, el respeto al derecho ajeno es la paz.",
        "Benito Juárez",
        "Manifiesto, 15 de julio de 1867",
    ),
    DailyQuote(
        "marti-libertad",
        "La libertad es el derecho de todo hombre a ser honrado y a pensar y hablar sin hipocresía.",
        "José Martí",
        "Escritos políticos",
    ),
    DailyQuote(
        "bolivar-luces",
        "La moral y las luces son nuestras primeras necesidades.",
        "Simón Bolívar",
        "Discurso de Angostura, 1819",
    ),
    DailyQuote(
        "mistral-nino",
        "Muchas cosas que necesitamos pueden esperar. El niño no.",
        "Gabriela Mistral",
        "Escritos sobre la educación",
    ),
    DailyQuote(
        "cortazar-encontrarnos",
        "Andábamos sin buscarnos, pero sabiendo que andábamos para encontrarnos.",
        "Julio Cortázar",
        "Rayuela",
    ),
    DailyQuote(
        "einstein-imaginacion",
        "La imaginación es más importante que el conocimiento.",
        "Albert Einstein",
        "Saturday Evening Post, 26 de octubre de 1929",
    ),
    DailyQuote(
        "einstein-bicicleta",
        "La vida es como andar en bicicleta. Para mantener el equilibrio hay que seguir en movimiento.",
        "Albert Einstein",
        "Carta a Eduard Einstein, 5 de febrero de 1930",
    ),
    DailyQuote(
        "newton-gigantes",
        "Si he visto más lejos, es porque me alcé sobre hombros de gigantes.",
        "Isaac Newton",
        "Carta a Robert Hooke, 5 de febrero de 1675",
    ),
    DailyQuote(
        "darwin-amor",
        "El amor por todas las criaturas vivas es el más noble atributo del ser humano.",
        "Charles Darwin",
        "El origen del hombre",
    ),
    DailyQuote(
        "curie-belleza",
        "Estoy entre quienes piensan que la ciencia tiene una gran belleza.",
        "Marie Curie",
        "Pierre Curie (biografía)",
    ),
    DailyQuote(
        "feynman-enganarte",
        "El primer principio es no engañarte a ti mismo, y tú eres la persona más fácil de engañar.",
        "Richard Feynman",
        "Cargo Cult Science, Caltech, 1974",
    ),
    DailyQuote(
        "sagan-pensar",
        "La ciencia es una manera de pensar, mucho más que un cuerpo de conocimiento.",
        "Carl Sagan",
        "El mundo y sus demonios",
    ),
    DailyQuote(
        "sagan-estrellas",
        "Estamos hechos de materia estelar.",
        "Carl Sagan",
        "Cosmos",
    ),
    DailyQuote(
        "galileo-matematica",
        "Está escrito en lengua matemática, y los caracteres son triángulos, círculos y otras figuras geométricas.",
        "Galileo Galilei",
        "Il Saggiatore, 1623",
    ),
    DailyQuote(
        "carson-naturaleza",
        "En la naturaleza nada existe solo.",
        "Rachel Carson",
        "Primavera silenciosa",
    ),
    DailyQuote(
        "lovelace-jacquard",
        "El motor analítico teje patrones algebraicos, igual que el telar de Jacquard teje flores y hojas.",
        "Ada Lovelace",
        "Notas sobre el boceto de la máquina analítica, Nota A",
    ),
    DailyQuote(
        "goodall-diferencia",
        "Lo que haces marca una diferencia, y tienes que decidir qué diferencia quieres marcar.",
        "Jane Goodall",
        "Discursos y escritos",
    ),
    DailyQuote(
        "leonardo-timon",
        "Quien se enamora de la práctica sin la ciencia es como el piloto que entra al mar sin timón ni brújula.",
        "Leonardo da Vinci",
        "Tratado de la pintura",
    ),
    DailyQuote(
        "mlk-injusticia",
        "La injusticia en cualquier lugar es una amenaza para la justicia en todas partes.",
        "Martin Luther King",
        "Carta desde la cárcel de Birmingham, 1963",
    ),
    DailyQuote(
        "mlk-amor",
        "El odio no puede expulsar al odio; solo el amor puede hacerlo.",
        "Martin Luther King",
        "La fuerza de amar",
    ),
    DailyQuote(
        "mandela-odio",
        "Nadie nace odiando a otra persona por el color de su piel.",
        "Nelson Mandela",
        "El largo camino hacia la libertad",
    ),
    DailyQuote(
        "malala-lapiz",
        "Un niño, un maestro, un libro y un lápiz pueden cambiar el mundo.",
        "Malala Yousafzai",
        "Discurso ante la Asamblea General de la ONU, 12 de julio de 2013",
    ),
    DailyQuote(
        "frank-bondad",
        "A pesar de todo, sigo creyendo que en el fondo las personas son buenas.",
        "Ana Frank",
        "Diario, 15 de julio de 1944",
    ),
    DailyQuote(
        "keller-aventura",
        "La vida es una aventura audaz, o no es nada.",
        "Helen Keller",
        "Let Us Have Faith",
    ),
    DailyQuote(
        "douglass-lucha",
        "Si no hay lucha, no hay progreso.",
        "Frederick Douglass",
        "Discurso «West India Emancipation», 1857",
    ),
    DailyQuote(
        "roosevelt-inferior",
        "Nadie puede hacerte sentir inferior sin tu consentimiento.",
        "Eleanor Roosevelt",
        "This Is My Story, 1937",
    ),
    DailyQuote(
        "woolf-habitacion",
        "Una mujer debe tener dinero y una habitación propia para escribir.",
        "Virginia Woolf",
        "Una habitación propia",
    ),
    DailyQuote(
        "wilde-estrellas",
        "Todos estamos en la cuneta, pero algunos miramos las estrellas.",
        "Oscar Wilde",
        "El abanico de lady Windermere",
    ),
    DailyQuote(
        "dickinson-esperanza",
        "La esperanza es esa cosa con plumas que se posa en el alma.",
        "Emily Dickinson",
        "«Hope is the thing with feathers»",
    ),
    DailyQuote(
        "whitman-multitudes",
        "Soy inmenso, contengo multitudes.",
        "Walt Whitman",
        "Canto de mí mismo, 51",
    ),
    DailyQuote(
        "thoreau-bosques",
        "Fui a los bosques porque quería vivir deliberadamente.",
        "Henry David Thoreau",
        "Walden",
    ),
    DailyQuote(
        "twain-valor",
        "El valor es resistencia al miedo, dominio del miedo, no ausencia de miedo.",
        "Mark Twain",
        "Pudd'nhead Wilson, «El calendario de Pudd'nhead Wilson»",
    ),
    DailyQuote(
        "angelou-levanto",
        "Y aun así, me levanto.",
        "Maya Angelou",
        "Poema «Still I Rise»",
    ),
    DailyQuote(
        "morrison-libro",
        "Si hay un libro que quieres leer y todavía no existe, tienes que escribirlo.",
        "Toni Morrison",
        "Discurso ante el Ohio Arts Council, 1981",
    ),
    DailyQuote(
        "baldwin-enfrentar",
        "No todo lo que se enfrenta se puede cambiar, pero nada puede cambiarse hasta que se enfrenta.",
        "James Baldwin",
        "«As Much Truth as One Can Bear», The New York Times, 1962",
    ),
    DailyQuote(
        "lorde-herramientas",
        "Las herramientas del amo nunca desmantelarán la casa del amo.",
        "Audre Lorde",
        "«The Master's Tools Will Never Dismantle the Master's House», 1979",
    ),
    DailyQuote(
        "hooks-amor",
        "El amor es un acto de voluntad: a la vez una intención y una acción.",
        "bell hooks",
        "All About Love",
    ),
    DailyQuote(
        "gibran-trabajo",
        "El trabajo es amor hecho visible.",
        "Khalil Gibran",
        "El profeta",
    ),
    DailyQuote(
        "huxley-hechos",
        "Los hechos no dejan de existir porque se los ignore.",
        "Aldous Huxley",
        "Proper Studies, 1927",
    ),
    DailyQuote(
        "wiesel-indiferencia",
        "Lo contrario del amor no es el odio, sino la indiferencia.",
        "Elie Wiesel",
        "Entrevista, U.S. News & World Report, 27 de octubre de 1986",
    ),
    DailyQuote(
        "levi-conocer",
        "Si comprender es imposible, conocer es necesario, porque lo que pasó puede volver a ocurrir.",
        "Primo Levi",
        "Si esto es un hombre, apéndice",
    ),
    DailyQuote(
        "popper-ignorancia",
        "Nuestro conocimiento solo puede ser finito; nuestra ignorancia es necesariamente infinita.",
        "Karl Popper",
        "Conjeturas y refutaciones",
    ),
    DailyQuote(
        "huerta-si-se-puede",
        "Sí se puede.",
        "Dolores Huerta",
        "Lema de la huelga de la United Farm Workers, 1972",
    ),
)


# OpenRouter TTS answers HTTP 400 (content moderation) on some of these
# lines — the 2026-10-13 briefing died on «Una vida sin examen no merece
# ser vivida.» Match the start of a word, after stripping accents, so
# "vivida" and "murió" are caught and "olvidar" / "matemática" are not.
# Longest stem first: replacement (in the audio stage) depends on order.
MODERATION_SENSITIVE_STEMS: tuple[str, ...] = (
    "suicid",  # suicidio, suicida
    "asesin",  # asesinato, asesino
    "homicid",
    "cadaver",
    "genocid",
    "masacr",
    "tortur",
    "sangr",  # sangre, sangriento
    "muert",  # muerte, muerto
    "morir",
    "matar",
    "mata",  # mata, mató, matan
    "muer",  # muere, mueren
    "muri",  # murió, murieron
    "vivid",  # vivida
    "vivir",
    "vivi",  # vivió, vivía, vivimos
    "vida",  # vida, vidas
    "viv",  # vivo, vivas, viven
)

_LETTER_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def fold_accents(text: str) -> str:
    """Lowercase and strip combining marks so 'murió' matches 'murio'."""
    decomposed = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def word_moderation_stem(word: str) -> str | None:
    """Stem from ``MODERATION_SENSITIVE_STEMS`` if `word` starts with one."""
    folded = fold_accents(word)
    if not folded.isalpha():
        return None
    for stem in MODERATION_SENSITIVE_STEMS:
        if folded.startswith(stem):
            return stem
    return None


def text_has_moderation_stem(text: str) -> bool:
    """True when spoken text contains a moderation-sensitive word."""
    return any(word_moderation_stem(match.group(0)) for match in _LETTER_WORD.finditer(text or ""))


def quote_is_moderation_sensitive(quote: DailyQuote) -> bool:
    """True when the spoken line or its author would trip TTS moderation.

    The bibliographic ``source`` is never read aloud, so a title like
    "De la brevedad de la vida" does not make the quote ineligible.
    """
    return text_has_moderation_stem(quote.text) or text_has_moderation_stem(quote.author)


def _clean_author(author: str) -> str:
    return " ".join((author or "").split()).rstrip(".")


def _wrap_quotation(quoted: str) -> str:
    quoted = " ".join((quoted or "").split())
    if quoted.startswith("«") and quoted.endswith("»"):
        return quoted
    return f"«{quoted.strip('«» ').strip()}»"


def _parse_quotation_and_author(text: str) -> tuple[str, str] | None:
    """Author and «quotation» from a closing line or a legacy spoken quote."""
    raw = " ".join((text or "").split())
    if not raw:
        return None
    match = _CLOSING_WITH_AUTHOR_RE.match(raw)
    if match:
        return _clean_author(match.group(1)), match.group(2).strip()
    match = _QUOTATION_AND_AUTHOR_RE.match(raw)
    if match:
        author = _clean_author(match.group(2))
        if author:
            return author, match.group(1).strip()
    match = _QUOTATION_ONLY_RE.match(raw)
    if match:
        return "", match.group(1).strip()
    return None


def format_closing_quote(author: str, quoted: str) -> str:
    """Spoken close: lead-in and quotation in one sentence."""
    author = _clean_author(author)
    quoted = _wrap_quotation(quoted)
    if author:
        return f"Y para terminar, una frase de {author}: {quoted}"
    return f"Y para terminar, una frase: {quoted}"


def format_closing_quote_fallback(author: str, quoted: str) -> str:
    """Second wording when TTS blocks the primary lead-in.

    The quotation stays verbatim. Only the framing sentence changes, and it
    avoids the line OpenRouter has been rejecting.
    """
    author = _clean_author(author)
    quoted = _wrap_quotation(quoted)
    if author:
        return f"Les dejo una idea de {author}: {quoted}"
    return f"Les dejo esta idea: {quoted}"


def reword_closing_quote(text: str) -> str:
    """Alternate lead-in for a blocked frase del día. The quotation is kept."""
    parsed = _parse_quotation_and_author(text)
    if not parsed or not parsed[0]:
        return (text or "").strip()
    author, quoted = parsed
    primary = format_closing_quote(author, quoted)
    if (text or "").strip() == primary:
        return format_closing_quote_fallback(author, quoted)
    return primary


def rephrase_legacy_quote_chunk(text: str) -> str:
    """Rewrite a chunk that still starts with the blocked lead-in."""
    raw = (text or "").strip()
    if not raw or is_standalone_quote_lead_in(raw):
        return raw
    if _PRIMARY_OPEN_RE.match(raw) or _FALLBACK_OPEN_RE.match(raw):
        return raw
    if not _LEGACY_INTRO_WITH_BODY_RE.match(raw):
        return raw
    body = _LEGACY_INTRO_STRIP_RE.sub("", raw, count=1).strip()
    parsed = _parse_quotation_and_author(body)
    if not parsed:
        return raw
    return format_closing_quote(parsed[0], parsed[1])


def is_standalone_quote_lead_in(text: str) -> bool:
    """True when a chunk is only the lead-in, with no quotation to speak."""
    raw = " ".join((text or "").split())
    if not raw or "«" in raw or "»" in raw:
        return False
    return bool(_LEGACY_INTRO_LINE_RE.match(raw) or _BARE_AUTHOR_LEAD_RE.match(raw))


def merge_lead_in_and_quote(lead_in: str, quote_body: str) -> str:
    """One spoken sentence. The bare lead-in is not returned on its own."""
    parsed = _parse_quotation_and_author(quote_body)
    if parsed and parsed[0]:
        return format_closing_quote(parsed[0], parsed[1])
    body = (quote_body or "").strip()
    lead = " ".join((lead_in or "").split())
    author_match = re.match(
        r"^(?:Y para terminar, una frase de|Les dejo una idea de)\s+([^:«»]+):\s*$",
        lead,
        re.IGNORECASE,
    )
    if author_match:
        return format_closing_quote(author_match.group(1), body)
    if body:
        parsed_body = _parse_quotation_and_author(body)
        if parsed_body:
            return format_closing_quote(parsed_body[0], parsed_body[1])
        return format_closing_quote("", body)
    return format_closing_quote("", " ")


def is_quote_intro(text: str) -> bool:
    """True when `text` opens the spoken frase-del-día close."""
    raw = (text or "").strip()
    if not raw:
        return False
    first = raw.splitlines()[0].strip()
    if _LEGACY_INTRO_LINE_RE.match(first) or _LEGACY_INTRO_WITH_BODY_RE.match(first):
        return True
    if _PRIMARY_OPEN_RE.match(first) and "«" in raw:
        return True
    if _FALLBACK_OPEN_RE.match(first) and "«" in raw:
        return True
    return False


def spoken_quote(quote: DailyQuote) -> str:
    """Quotation plus author, the legacy paragraph that followed the lead-in."""
    return f"«{quote.text.strip()}» {quote.author.strip()}."


def quote_paragraphs(quote: DailyQuote) -> list[str]:
    """The closing quotation as a single paragraph.

    A blank line used to separate ``QUOTE_INTRO`` from the quote, and TTS
    then sent that lead-in alone. OpenRouter blocks that chunk as
    PROHIBITED_CONTENT, which dropped the quotation. Lead-in and quote now
    share one paragraph.
    """
    return [format_closing_quote(quote.author, f"«{quote.text.strip()}»")]


def date_from_folder(folder_name: str | None) -> date:
    """Briefing day from a harvest folder like '20260313-103500'.

    The folder stamp is America/Argentina/Buenos_Aires. Without one, use
    today's date in that timezone.
    """
    name = folder_name or ""
    if len(name) >= 8 and name[:8].isdigit():
        return date(int(name[0:4]), int(name[4:6]), int(name[6:8]))
    return datetime.now(_BRIEFING_TZ).date()


def _parse_date(value: str) -> date | None:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _by_id(quotes: Sequence[DailyQuote]) -> dict[str, DailyQuote]:
    return {quote.id: quote for quote in quotes}


def select_daily_quote(
    on: date,
    history: Sequence[dict],
    quotes: Sequence[DailyQuote] = QUOTES,
    window_days: int = QUOTE_REUSE_WINDOW_DAYS,
    blocked: Callable[[DailyQuote], bool] | None = None,
) -> DailyQuote:
    """Pick a quote for `on` that was not used in the previous `window_days`.

    If this date already has a recorded quote that is still in the catalog
    and is not moderation-sensitive, return that one (a second run the same
    morning does not rotate). When every selectable quote was used inside
    the window, reuse the one aired longest ago.

    Quotes whose spoken text contains a moderation-sensitive word (vida,
    muerte, matar, sangre, …) stay in the catalog but are never returned.
    A same-day history entry pointing at one of them is ignored.

    ``blocked`` is an optional extra eligibility check (Jev moderation). It
    is consulted only for a quote the date rules would otherwise air, and a
    ``True`` result skips that quote. Dates and the reuse window stay here.
    """
    speakable = tuple(quote for quote in quotes if not quote_is_moderation_sensitive(quote))
    if not speakable:
        raise ValueError("quote catalog is empty")

    decisions: dict[str, bool] = {}

    def _is_blocked(quote: DailyQuote) -> bool:
        if blocked is None:
            return False
        if quote.id not in decisions:
            decisions[quote.id] = bool(blocked(quote))
        return decisions[quote.id]

    known = _by_id(speakable)
    on_key = on.isoformat()
    for entry in reversed(list(history)):
        if entry.get("date") == on_key and entry.get("id") in known:
            chosen = known[entry["id"]]
            if not _is_blocked(chosen):
                return chosen
            break

    cutoff = on - timedelta(days=window_days)
    used: set[str] = set()
    last_used: dict[str, date] = {}
    for entry in history:
        quoted_on = _parse_date(str(entry.get("date", "")))
        quote_id = entry.get("id")
        if quoted_on is None or not quote_id or quote_id not in known:
            continue
        if quoted_on >= cutoff:
            used.add(quote_id)
        previous = last_used.get(quote_id)
        if previous is None or quoted_on > previous:
            last_used[quote_id] = quoted_on

    for quote in speakable:
        if quote.id in used or _is_blocked(quote):
            continue
        return quote

    pool = tuple(quote for quote in speakable if not _is_blocked(quote))
    if not pool:
        logger.warning("Jev blocked every speakable quote; using the stem-safe catalog")
        pool = speakable

    def _oldest(quote: DailyQuote) -> tuple[date, int]:
        return (last_used.get(quote.id, date.min), speakable.index(quote))

    return min(pool, key=_oldest)


def _prune(history: Iterable[dict], on: date, window_days: int) -> list[dict]:
    cutoff = on - timedelta(days=window_days)
    kept: list[dict] = []
    for entry in history:
        quoted_on = _parse_date(str(entry.get("date", "")))
        quote_id = entry.get("id")
        if quoted_on is None or not quote_id:
            continue
        if quoted_on >= cutoff:
            kept.append({"date": quoted_on.isoformat(), "id": quote_id})
    return kept


def _read_history_lines(raw: str) -> list[dict]:
    entries: list[dict] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed quote-history line")
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def _upsert_today(history: Sequence[dict], on: date, quote_id: str) -> list[dict]:
    on_key = on.isoformat()
    kept = [entry for entry in history if entry.get("date") != on_key]
    kept.append({"date": on_key, "id": quote_id})
    return kept


def quote_for_briefing(
    folder_name: str | None,
    path: str = QUOTE_HISTORY_PATH,
    on: date | None = None,
    quotes: Sequence[DailyQuote] = QUOTES,
    window_days: int = QUOTE_REUSE_WINDOW_DAYS,
) -> DailyQuote:
    """Select today's quote and remember it. Safe if publish and script run together."""
    briefing_date = on or date_from_folder(folder_name)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    from src.core.jev_filter import open_jev_session, quote_blocked_by_jev

    session = open_jev_session()
    blocked = (lambda quote: quote_blocked_by_jev(session, quote)) if session is not None else None
    try:
        with open(path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                history = _read_history_lines(handle.read())
                chosen = select_daily_quote(
                    briefing_date,
                    history,
                    quotes=quotes,
                    window_days=window_days,
                    blocked=blocked,
                )
                updated = _prune(
                    _upsert_today(history, briefing_date, chosen.id),
                    briefing_date,
                    window_days,
                )
                handle.seek(0)
                handle.truncate()
                for entry in updated:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        if session is not None:
            session.close()

    logger.info("Frase del día: %s (%s)", chosen.id, chosen.author)
    return chosen
