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
