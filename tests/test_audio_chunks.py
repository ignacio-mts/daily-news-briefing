"""Unit tests for TTS chunking and section-header silence."""

import os
import tempfile

import numpy as np
import soundfile as sf

from src.core.audio_maker import AudioMaker


def _write_tone(path: str, seconds: float = 0.1, sr: int = 24000, amp: int = 1000) -> None:
    n = int(sr * seconds)
    tone = np.full(n, amp, dtype=np.int16)
    sf.write(path, tone, sr, subtype="PCM_16")


def test_is_section_header_chunk():
    assert AudioMaker._is_section_header_chunk("Argentina.")
    assert AudioMaker._is_section_header_chunk("Ciberseguridad.")
    assert not AudioMaker._is_section_header_chunk(
        "Inflación de febrero.\n\nSegún Infobae, el índice trepó."
    )
    assert not AudioMaker._is_section_header_chunk("")


def test_concat_inserts_silence_after_category_header():
    sr = 24000
    gap_ms = 500
    with tempfile.TemporaryDirectory() as tmp:
        header = os.path.join(tmp, "h.wav")
        story = os.path.join(tmp, "s.wav")
        out = os.path.join(tmp, "out.wav")
        _write_tone(header, seconds=0.05, sr=sr)
        _write_tone(story, seconds=0.05, sr=sr)

        AudioMaker._concat_wavs(
            [header, story],
            out,
            chunk_texts=["Argentina.", "Inflación de febrero.\n\nSegún Infobae, pasó esto."],
            header_gap_ms=gap_ms,
        )
        data, out_sr = sf.read(out, dtype="int16")
        assert out_sr == sr
        expected_min = int(sr * (0.05 + 0.05 + gap_ms / 1000.0)) - 2
        assert len(data) >= expected_min
        # Middle of the file should contain the inserted silence (near-zero).
        mid = data[int(sr * 0.05) : int(sr * 0.05) + int(sr * gap_ms / 1000.0)]
        assert np.max(np.abs(mid)) == 0


def test_concat_pauses_before_frase_del_dia():
    """The closing quote gets 800 ms of silence before the merged chunk.

    The quotation is short enough to look like a section header. That must
    not add a second pause between the quote and the sign-off.
    """
    from src.core.audio_maker import QUOTE_LEAD_IN_MS

    sr = 24000
    gap_ms = QUOTE_LEAD_IN_MS
    header_gap_ms = 500
    story = (
        "Según Infobae y Página 12, el índice de febrero trepó y el Gobierno "
        "evalúa qué hacer con el dato de la semana."
    )
    closing = "Y para terminar, una frase de Horacio: «Atrévete a saber.»"
    assert len(closing) <= 100
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name in ("story", "quote", "outro"):
            path = os.path.join(tmp, f"{name}.wav")
            _write_tone(path, seconds=0.05, sr=sr)
            paths.append(path)
        out = os.path.join(tmp, "out.wav")
        AudioMaker._concat_wavs(
            paths,
            out,
            chunk_texts=[
                story,
                closing,
                "Este fue el Estado de las cosas, hasta la próxima edición.",
            ],
            header_gap_ms=header_gap_ms,
            quote_gap_ms=gap_ms,
        )
        data, out_sr = sf.read(out, dtype="int16")
        assert out_sr == sr
        story_n = int(sr * 0.05)
        gap_n = int(sr * gap_ms / 1000.0)
        pause = data[story_n : story_n + gap_n]
        assert len(pause) == gap_n
        assert np.max(np.abs(pause)) == 0
        # The quote tone starts again once the pause ends.
        quote_at = story_n + gap_n
        assert np.max(np.abs(data[quote_at : quote_at + 50])) > 0
        # No section-header gap between the quote and the sign-off.
        outro_at = quote_at + story_n
        assert np.max(np.abs(data[outro_at : outro_at + 50])) > 0


def test_split_keeps_frase_del_dia_out_of_story_chunks():
    from src.core.daily_quote import DailyQuote, is_standalone_quote_lead_in
    from src.core.radio_script_writer import _OUTRO, assemble_radio_script

    quote = DailyQuote(
        "x",
        "La vida no es la que uno vivió, sino la que uno recuerda y cómo la recuerda para contarla.",
        "Gabriel García Márquez",
        "Vivir para contarla",
    )
    script = assemble_radio_script(
        "Buenos días. Hoy es viernes.",
        "En Buenos Aires, máxima de dieciocho grados y cielo nublado durante la mañana.",
        [
            (
                "Argentina",
                "Inflación de febrero.\n\nSegún Infobae, el índice trepó al tres coma nueve por ciento. El Gobierno evalúa la respuesta.",
            ),
        ],
        daily_quote=quote,
    )
    chunks = AudioMaker._split_into_chunks(script)
    assert chunks[-1] == _OUTRO
    quote_chunks = [chunk for chunk in chunks if "García Márquez" in chunk]
    assert quote_chunks == [
        "Y para terminar, una frase de Gabriel García Márquez: "
        "«La vida no es la que uno vivió, sino la que uno recuerda y cómo la recuerda para contarla.»"
    ]
    quote_idx = chunks.index(quote_chunks[0])
    assert "Inflación" not in chunks[quote_idx]
    assert "Según Infobae" not in chunks[quote_idx]
    assert quote_idx < len(chunks) - 1
    assert all(not is_standalone_quote_lead_in(chunk) for chunk in chunks)


def test_lead_in_is_never_a_standalone_chunk():
    """The bare 'Para cerrar, la frase del día:' line is not its own TTS chunk.

    OpenRouter blocks that chunk as PROHIBITED_CONTENT even when the quote
    itself is harmless (Epicteto, two days running). The lead-in travels
    with the quotation, including when an older script still has them apart.
    """
    from src.core.daily_quote import (
        QUOTE_INTRO,
        QUOTES,
        is_standalone_quote_lead_in,
        spoken_quote,
    )
    from src.core.radio_script_writer import _OUTRO, assemble_radio_script

    stories = [
        (
            "Argentina",
            "Inflación de febrero.\n\nSegún Infobae, el índice trepó al tres coma nueve por ciento. El Gobierno evalúa la respuesta.",
        )
    ]
    quote_ids = (
        "epicteto-enquiridion-juicios",
        "epicteto-enquiridion-depende",
        "horacio-sapere",
        "descartes-pienso",
    )
    for quote_id in quote_ids:
        quote = next(item for item in QUOTES if item.id == quote_id)
        script = assemble_radio_script(
            "Buenos días. Hoy es viernes.",
            "En Buenos Aires, máxima de dieciocho grados y cielo nublado.",
            stories,
            daily_quote=quote,
        )
        chunks = AudioMaker._split_into_chunks(script)
        _assert_no_standalone_lead_in(chunks)
        assert [chunk for chunk in chunks if "«" in chunk] == [
            f"Y para terminar, una frase de {quote.author}: «{quote.text}»"
        ]
        assert chunks[-1] == _OUTRO
        assert "Inflación" not in chunks[-2]

    epicteto = next(item for item in QUOTES if item.id == "epicteto-enquiridion-juicios")
    legacy = assemble_radio_script(
        "Buenos días. Hoy es viernes.",
        "En Buenos Aires, máxima de dieciocho grados y cielo nublado.",
        stories,
        daily_quote=epicteto,
    ).replace(
        f"Y para terminar, una frase de {epicteto.author}: «{epicteto.text}»",
        f"{QUOTE_INTRO}\n\n{spoken_quote(epicteto)}",
    )
    assert QUOTE_INTRO in legacy
    legacy_chunks = AudioMaker._split_into_chunks(legacy)
    _assert_no_standalone_lead_in(legacy_chunks)
    assert any(
        chunk.startswith("Y para terminar, una frase de Epicteto:") and "«" in chunk
        for chunk in legacy_chunks
    )
    assert legacy_chunks[-1] == _OUTRO

    # The lead-in with nothing after it is dropped, not spoken on its own.
    dropped = AudioMaker._split_into_chunks(f"Buenos días.\n\n{QUOTE_INTRO}\n\n{_OUTRO}")
    _assert_no_standalone_lead_in(dropped)
    assert QUOTE_INTRO not in "\n".join(dropped)
    assert dropped[-1] == _OUTRO

    tiny = AudioMaker._split_into_chunks(f"{QUOTE_INTRO}\n\n{spoken_quote(epicteto)}")
    _assert_no_standalone_lead_in(tiny)
    assert tiny == [
        f"Y para terminar, una frase de {epicteto.author}: «{epicteto.text}»"
    ]


def _assert_no_standalone_lead_in(chunks: list[str]) -> None:
    from src.core.daily_quote import QUOTE_INTRO, is_standalone_quote_lead_in

    for chunk in chunks:
        assert not is_standalone_quote_lead_in(chunk)
        assert chunk.strip() != QUOTE_INTRO
        assert "Para cerrar, la frase del día" not in chunk
