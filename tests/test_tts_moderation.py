"""TTS moderation: retry a rejected chunk once, then skip it.

A 400 from OpenRouter used to abort the whole briefing. The frase del día
is one chunk (lead-in plus quotation). A block retries a reworded lead-in,
then drops that chunk; other failures still abort.
"""

import io
import threading
import wave
from types import SimpleNamespace

import pytest

from src.core.audio_maker import (
    AudioMaker,
    ContentRejectedError,
    ElevenLabsTTSProvider,
    OpenRouterTTSProvider,
    _is_content_rejection,
    _quote_section_indexes,
    sanitize_tts_text,
)
from src.core.daily_quote import (
    QUOTE_INTRO,
    QUOTES,
    DailyQuote,
    is_standalone_quote_lead_in,
)
from src.core.radio_script_writer import _OUTRO, assemble_radio_script


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x10\x00" * 480)
    return buf.getvalue()


WAV = _wav_bytes()


class _Provider:
    def __init__(self, decide):
        self.name = "OpenRouter"
        self.calls: list[str] = []
        self._decide = decide
        self._lock = threading.Lock()

    def synthesize(self, text: str):
        with self._lock:
            self.calls.append(text)
        result = self._decide(text)
        if isinstance(result, BaseException):
            raise result
        return result


def _maker(provider: _Provider) -> AudioMaker:
    maker = AudioMaker.__new__(AudioMaker)
    maker._providers = [provider]
    maker._providers_lock = threading.Lock()
    return maker


def _script(story: str, quote: DailyQuote) -> str:
    return assemble_radio_script(
        "Buenos días. Hoy es martes.",
        "En Buenos Aires, máxima de dieciocho grados y cielo nublado durante la mañana.",
        [("Argentina", story)],
        daily_quote=quote,
    )


SOCRATES = DailyQuote(
    "socrates-apologia-vida",
    "Una vida sin examen no merece ser vivida.",
    "Sócrates",
    "Platón, Apología de Sócrates, 38a",
)
DESCARTES = DailyQuote(
    "descartes-pienso",
    "Pienso, luego existo.",
    "René Descartes",
    "Discurso del método, IV",
)
STORY = (
    "Inflación de febrero.\n\n"
    "Según Infobae, el índice trepó al tres coma nueve por ciento. "
    "El Gobierno evalúa la respuesta."
)


class _ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"Error code: {status} - {{'error': {{'message': '{message}'}}}}")
        self.status_code = status


def test_rejection_classifier_treats_moderation_400_as_skippable():
    assert _is_content_rejection("Error code: 400 - {'error': {'message': 'content moderation'}}")
    assert _is_content_rejection("Error code: 400 - PROHIBITED_CONTENT", 400)
    assert _is_content_rejection("content moderation")
    assert _is_content_rejection("invalid voice", 400)
    assert _is_content_rejection("content moderation", 403)
    assert not _is_content_rejection("Error code: 500 - boom")
    assert not _is_content_rejection("Error code: 401 - bad key")
    assert not _is_content_rejection("Invalid API key", 403)
    assert not _is_content_rejection("rate limit", 429)


def test_sanitize_softens_sensitive_words_only():
    assert (
        sanitize_tts_text("Una vida sin examen no merece ser vivida.")
        == "Una existencia sin examen no merece ser plena."
    )
    assert sanitize_tts_text("El ministro murió ayer.") == "El ministro perdió ayer."
    assert sanitize_tts_text("Hay que olvidar la matemática y pensar.") == (
        "Hay que olvidar la matemática y pensar."
    )
    assert sanitize_tts_text("Pienso, luego existo.") == "Pienso, luego existo."


def test_quote_section_is_the_merged_chunk():
    chunks = [
        "Buenos días.",
        "Y para terminar, una frase de René Descartes: «Pienso, luego existo.»",
        _OUTRO,
    ]
    assert _quote_section_indexes(chunks) == {1}


def test_quote_section_still_covers_a_split_intro_and_line():
    # If a bare lead-in reaches indexing, dropping it still drops the quote.
    chunks = [
        "Buenos días.",
        QUOTE_INTRO,
        "«Pienso, luego existo.» René Descartes.",
        _OUTRO,
    ]
    assert _quote_section_indexes(chunks) == {1, 2}


def test_synthesize_retries_once_with_sanitized_text():
    provider = _Provider(
        lambda text: (
            ContentRejectedError("Error code: 400 - content moderation", status_code=400)
            if "vida" in text or "vivida" in text
            else WAV
        )
    )
    wav = _maker(provider)._synthesize("Una vida sin examen no merece ser vivida.")
    assert wav == WAV
    assert provider.calls == [
        "Una vida sin examen no merece ser vivida.",
        "Una existencia sin examen no merece ser plena.",
    ]


def test_quote_retry_rewords_the_lead_in_and_keeps_the_quotation():
    primary = (
        "Y para terminar, una frase de Epicteto: "
        "«Hay cosas que dependen de nosotros y otras que no.»"
    )
    provider = _Provider(
        lambda text: (
            ContentRejectedError("Error code: 400 - PROHIBITED_CONTENT", status_code=400)
            if text.startswith("Y para terminar")
            else WAV
        )
    )
    wav = _maker(provider)._synthesize(primary, sanitize=False)
    assert wav == WAV
    assert provider.calls == [
        primary,
        "Les dejo una idea de Epicteto: «Hay cosas que dependen de nosotros y otras que no.»",
    ]


def test_synthesize_gives_up_after_the_second_rejection():
    provider = _Provider(
        lambda text: ContentRejectedError("content moderation", status_code=400)
    )
    with pytest.raises(ContentRejectedError):
        _maker(provider)._synthesize("Pienso, luego existo.")
    assert provider.calls == ["Pienso, luego existo.", "Pienso, luego existo."]


def test_synthesize_does_not_retry_a_server_error():
    provider = _Provider(lambda text: RuntimeError("Error code: 500 - upstream"))
    assert _maker(provider)._synthesize("Buenos días.") is None
    assert provider.calls == ["Buenos días."]


def _capture_concat(monkeypatch):
    captured: dict = {}
    original = AudioMaker._concat_wavs

    def spy(wav_paths, output_path, chunk_texts=None, **kwargs):
        captured["texts"] = list(chunk_texts or [])
        return original(wav_paths, output_path, chunk_texts=chunk_texts, **kwargs)

    monkeypatch.setattr(AudioMaker, "_concat_wavs", staticmethod(spy))
    return captured


def test_blocked_quote_is_omitted_and_the_briefing_continues(tmp_path, monkeypatch, caplog):
    """The 2026-10-13 failure: moderation on the Socrates chunk aborted everything."""
    caplog.set_level("WARNING")
    captured = _capture_concat(monkeypatch)
    provider = _Provider(
        lambda text: (
            RuntimeError(
                "OpenRouter TTS failed: Error code: 400 - "
                "{'error': {'message': 'content moderation'}}"
            )
            if "Sócrates" in text
            else WAV
        )
    )
    script = _script(STORY, SOCRATES)
    chunks = AudioMaker._split_into_chunks(script)
    assert any("Sócrates" in chunk for chunk in chunks)
    assert all(not is_standalone_quote_lead_in(chunk) for chunk in chunks)
    assert sum("Sócrates" in chunk for chunk in chunks) == 1

    result = _maker(provider).generate_audio(script, str(tmp_path / "briefing.wav"))

    assert result
    spoken = "\n".join(captured["texts"])
    assert "frase del día" not in spoken
    assert "Sócrates" not in spoken
    assert "Buenos días" in spoken
    assert _OUTRO in spoken
    assert len(captured["texts"]) == len(chunks) - 1
    quotation = "«Una vida sin examen no merece ser vivida.»"
    socrates_calls = [call for call in provider.calls if "Sócrates" in call]
    assert socrates_calls == [
        f"Y para terminar, una frase de Sócrates: {quotation}",
        f"Les dejo una idea de Sócrates: {quotation}",
    ]
    assert "existencia" not in " ".join(provider.calls)
    assert "Omitting the frase del día" in caplog.text
    assert "skipping" in caplog.text


def test_prohibited_lead_in_keeps_the_reworded_quote(tmp_path, monkeypatch, caplog):
    """The production miss: a harmless quote dropped because the lead-in was blocked."""
    caplog.set_level("WARNING")
    captured = _capture_concat(monkeypatch)
    epicteto = next(quote for quote in QUOTES if quote.id == "epicteto-enquiridion-juicios")
    provider = _Provider(
        lambda text: (
            ContentRejectedError("Error code: 400 - PROHIBITED_CONTENT", status_code=400)
            if "Para cerrar" in text or text.startswith("Y para terminar")
            else WAV
        )
    )
    script = _script(STORY, epicteto)
    chunks = AudioMaker._split_into_chunks(script)
    assert all(not is_standalone_quote_lead_in(chunk) for chunk in chunks)
    assert not any("Para cerrar" in chunk for chunk in chunks)

    result = _maker(provider).generate_audio(script, str(tmp_path / "briefing.wav"))

    assert result
    spoken = "\n".join(captured["texts"])
    assert "Epicteto" in spoken
    assert "«No son las cosas" in spoken
    assert _OUTRO in spoken
    assert len(captured["texts"]) == len(chunks)
    assert any(call.startswith("Y para terminar, una frase de Epicteto:") for call in provider.calls)
    assert any(call.startswith("Les dejo una idea de Epicteto:") for call in provider.calls)
    assert "Omitting the frase del día" not in caplog.text


def test_blocked_story_chunk_is_skipped_and_the_quote_stays(tmp_path, monkeypatch):
    captured = _capture_concat(monkeypatch)
    provider = _Provider(
        lambda text: (
            ContentRejectedError("HTTP 400 content moderation", status_code=400)
            if "BLOQUEADO" in text
            else WAV
        )
    )
    story = STORY.replace("Inflación de febrero.", "Dato BLOQUEADO.")
    script = _script(story, DESCARTES)

    result = _maker(provider).generate_audio(script, str(tmp_path / "briefing.wav"))

    assert result
    spoken = "\n".join(captured["texts"])
    assert "BLOQUEADO" not in spoken
    assert "Y para terminar, una frase de René Descartes:" in spoken
    assert "«Pienso, luego existo.»" in spoken
    assert "Descartes" in spoken
    assert _OUTRO in spoken


def test_sanitized_retry_keeps_the_chunk(tmp_path, monkeypatch):
    captured = _capture_concat(monkeypatch)
    provider = _Provider(
        lambda text: (
            ContentRejectedError("Error code: 400 - content moderation", status_code=400)
            if "murió" in text
            else WAV
        )
    )
    story = (
        "El ministro murió.\n\n"
        "Según Infobae y Página 12, el ministro murió ayer durante la sesión "
        "y el Congreso suspendió el debate por el resto de la semana."
    )
    script = _script(story, DESCARTES)

    result = _maker(provider).generate_audio(script, str(tmp_path / "briefing.wav"))

    assert result
    spoken = "\n".join(captured["texts"])
    assert "murió" in spoken  # original text still marks the chunk; audio used the retry
    assert "Y para terminar, una frase de René Descartes:" in spoken
    assert any("perdió" in call for call in provider.calls)


def test_non_moderation_failure_still_aborts(tmp_path, monkeypatch):
    captured = _capture_concat(monkeypatch)
    provider = _Provider(
        lambda text: RuntimeError("Error code: 500 - upstream") if "Inflación" in text else WAV
    )
    script = _script(STORY, DESCARTES)

    assert _maker(provider).generate_audio(script, str(tmp_path / "briefing.wav")) is None
    assert "texts" not in captured
    assert sum("Inflación" in call for call in provider.calls) == 1


def test_openrouter_400_raises_content_rejected_without_an_internal_retry():
    provider = OpenRouterTTSProvider("google/gemini-3.1-flash-tts-preview", "Aoede", "", "test-key")
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        raise _ApiError(400, "content moderation")

    provider._client = SimpleNamespace(
        audio=SimpleNamespace(speech=SimpleNamespace(create=create))
    )
    with pytest.raises(ContentRejectedError) as caught:
        provider.synthesize("Una vida sin examen no merece ser vivida.")
    assert calls["n"] == 1
    assert caught.value.status_code == 400


def test_openrouter_500_stays_a_hard_failure():
    provider = OpenRouterTTSProvider("openai/gpt-4o-mini-tts", "alloy", "", "test-key")
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        raise _ApiError(500, "upstream")

    provider._client = SimpleNamespace(
        audio=SimpleNamespace(speech=SimpleNamespace(create=create))
    )
    with pytest.raises(RuntimeError) as caught:
        provider.synthesize("Buenos días.")
    assert calls["n"] == 1
    assert not isinstance(caught.value, ContentRejectedError)


def test_elevenlabs_http_400_raises_content_rejected(monkeypatch):
    from http.client import HTTPMessage
    from urllib.error import HTTPError

    provider = ElevenLabsTTSProvider(api_key="k", voice_id="voice")
    calls = {"n": 0}

    def urlopen(req, timeout=120):
        calls["n"] += 1
        raise HTTPError(
            req.full_url,
            400,
            "Bad Request",
            HTTPMessage(),
            io.BytesIO(b'{"detail":"content moderation"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(ContentRejectedError) as caught:
        provider.synthesize("Una vida sin examen no merece ser vivida.")
    assert calls["n"] == 1
    assert caught.value.status_code == 400
