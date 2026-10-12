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
    """The closing quote gets a real silence before its spoken intro."""
    from src.core.audio_maker import QUOTE_LEAD_IN_MS

    sr = 24000
    gap_ms = QUOTE_LEAD_IN_MS
    story = (
        "Según Infobae y Página 12, el índice de febrero trepó y el Gobierno "
        "evalúa qué hacer con el dato de la semana."
    )
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name in ("story", "intro", "quote", "outro"):
            path = os.path.join(tmp, f"{name}.wav")
            _write_tone(path, seconds=0.05, sr=sr)
            paths.append(path)
        out = os.path.join(tmp, "out.wav")
        AudioMaker._concat_wavs(
            paths,
            out,
            chunk_texts=[
                story,
                "Para cerrar, la frase del día:",
                "«Pienso, luego existo.» René Descartes.",
                "Este fue el Estado de las cosas, hasta la próxima edición.",
            ],
            header_gap_ms=0,
            quote_gap_ms=gap_ms,
        )
        data, out_sr = sf.read(out, dtype="int16")
        assert out_sr == sr
        story_n = int(sr * 0.05)
        gap_n = int(sr * gap_ms / 1000.0)
        pause = data[story_n : story_n + gap_n]
        assert len(pause) == gap_n
        assert np.max(np.abs(pause)) == 0
        # The intro tone starts again once the pause ends.
        assert np.max(np.abs(data[story_n + gap_n : story_n + gap_n + 50])) > 0


def test_split_keeps_frase_del_dia_out_of_story_chunks():
    from src.core.daily_quote import QUOTE_INTRO, DailyQuote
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
    assert QUOTE_INTRO in chunks
    quote_idx = chunks.index(QUOTE_INTRO)
    assert "Inflación" not in chunks[quote_idx]
    assert "Según Infobae" not in chunks[quote_idx]
    assert chunks[quote_idx + 1].startswith("«La vida no es")
    assert "García Márquez" in chunks[quote_idx + 1]
    assert quote_idx + 1 < len(chunks) - 1
