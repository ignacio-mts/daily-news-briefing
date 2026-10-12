import os
import re
import subprocess
import tempfile
import time
import wave
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.core.daily_quote import is_quote_intro

logger = logging.getLogger("news_briefing")

# Beat before "Para cerrar, la frase del día", longer than a section-header gap
# so the close doesn't run into the last story.
QUOTE_LEAD_IN_MS = 800

_MAX_WORKERS = 2  # keep well below RPM quota limits
_RETRY_BASE_DELAY = 3  # seconds


def _is_quota_exhausted(err: str) -> bool:
    """True for daily quota or spending cap errors (not recoverable this run)."""
    u = err.upper()
    return (
        "SPENDING CAP" in u
        or "GENERATEREQUESTSPERDAY" in u.replace("_", "")
        or ("DAILY" in u and "QUOTA" in u)
    )


def _is_rate_limit(err: str) -> bool:
    return "429" in err or "RESOURCE_EXHAUSTED" in err or "TOO MANY REQUESTS" in err


class QuotaExhaustedError(Exception):
    """Raised when a provider's daily quota or spending cap is hit."""


# ---------------------------------------------------------------------------
# TTS Provider abstraction
# ---------------------------------------------------------------------------

class TTSProvider:
    """
    Base class for TTS providers. Each returns complete WAV file bytes.

    Subclasses set `max_chunk_chars` if the underlying API has a per-request
    character limit. When a semantic chunk exceeds this limit the provider
    must split internally (via `_split_text`) and concatenate the results,
    so that voice continuity is preserved at news-story boundaries.
    """

    name: str = "base"
    max_chunk_chars: int | None = None  # None = no limit

    def synthesize(self, text: str) -> bytes:
        """Synthesize text → complete WAV file bytes. Raises on failure."""
        raise NotImplementedError

    def _split_text(self, text: str) -> list[str]:
        """
        Split text into sub-chunks that each fit within max_chunk_chars.

        Priority order to avoid mid-story voice transitions:
          1. \\n\\n (news-story / paragraph boundaries)
          2. sentence endings (. ! ?)
          3. word boundaries (last resort)
        """
        if self.max_chunk_chars is None or len(text) <= self.max_chunk_chars:
            return [text]

        limit = self.max_chunk_chars
        chunks: list[str] = []

        def _flush(buf: str) -> None:
            if buf:
                chunks.append(buf)

        # Try splitting at paragraph boundaries first
        paragraphs = [p for p in re.split(r"\n\n+", text) if p.strip()]
        current = ""
        for para in paragraphs:
            candidate = (current + "\n\n" + para).strip() if current else para
            if len(candidate) <= limit:
                current = candidate
            else:
                _flush(current)
                if len(para) <= limit:
                    current = para
                else:
                    # Single paragraph exceeds limit — split at sentence boundaries
                    for sentence in re.split(r"(?<=[.!?])\s+", para):
                        candidate2 = (current + " " + sentence).strip() if current else sentence
                        if len(candidate2) <= limit:
                            current = candidate2
                        else:
                            _flush(current)
                            if len(sentence) <= limit:
                                current = sentence
                            else:
                                # Single sentence exceeds limit — word-boundary split
                                for word in sentence.split():
                                    trial = (current + " " + word).strip() if current else word
                                    if len(trial) <= limit:
                                        current = trial
                                    else:
                                        _flush(current)
                                        current = word
        _flush(current)
        return chunks or [text[:limit]]

    def _concat_wavs(self, wav_bytes_list: list[bytes]) -> bytes:
        """Concatenate multiple WAV byte payloads using soundfile + numpy."""
        import numpy as np
        import soundfile as sf

        all_frames = []
        sample_rate = None
        for wav_bytes in wav_bytes_list:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(wav_bytes)
                tmp_path = tmp.name
            try:
                data, sr = sf.read(tmp_path, dtype="int16", always_2d=False)
                if sample_rate is None:
                    sample_rate = sr
                all_frames.append(data)
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        combined = np.concatenate(all_frames)
        out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out.close()
        try:
            sf.write(out.name, combined, sample_rate, subtype="PCM_16")
            with open(out.name, "rb") as f:
                return f.read()
        finally:
            try:
                os.remove(out.name)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# OpenRouter TTS provider (OpenAI gpt-4o-mini-tts via OpenRouter)
# ---------------------------------------------------------------------------

class OpenRouterTTSProvider(TTSProvider):
    """
    TTS via OpenRouter's OpenAI-compatible audio/speech endpoint.

    - Uses the OpenAI SDK pointed at OpenRouter's base_url.
    - Style/accent direction is delivered one of two ways, depending on model:
        * OpenAI gpt-4o-mini-tts: via the dedicated `instructions` parameter
          (verified to pass through OpenRouter).
        * Google Gemini TTS (e.g. google/gemini-3.1-flash-tts-preview): Gemini
          has no `instructions` field for the speech endpoint, so the direction
          is prepended to the input text as a natural-language prompt — Gemini
          interprets the leading directive as style and speaks only the content.
          (Same approach the previous native Gemini provider used.)
    - max_chunk_chars = 4096 (per-request character limit). Longer scripts are
      split at story/sentence boundaries and concatenated.
    - Requests PCM (24kHz 16-bit mono) and wraps it in a WAV header so chunks
      concatenate cleanly via soundfile. (OpenRouter's TTS endpoint only
      supports mp3 and pcm — not wav.)
    """

    name = "OpenRouter"
    max_chunk_chars = 4096
    _PCM_SAMPLE_RATE = 24000

    def __init__(self, model: str, voice: str, instructions: str, api_key: str):
        from openai import OpenAI
        # Per-request timeout prevents a hung TTS request from stalling the whole
        # audio stage indefinitely; the provider retries once and the AudioMaker
        # can fall back. max_retries=0 so our own retry/backoff is authoritative.
        self._client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=120,
            max_retries=0,
        )
        self._model = model
        self._voice = voice
        self._instructions = instructions
        # Gemini TTS steers delivery via a leading prompt rather than the
        # `instructions` field; detect it so we route the direction correctly.
        self._style_in_prompt = "gemini" in model.lower() or model.lower().startswith("google/")

    def synthesize(self, text: str) -> bytes:
        sub_chunks = self._split_text(text)
        wav_parts = [self._call_api(s) for s in sub_chunks]
        if len(wav_parts) == 1:
            return wav_parts[0]
        return self._concat_wavs(wav_parts)

    def _call_api(self, text: str) -> bytes:
        input_text = text
        kwargs: dict = dict(
            model=self._model,
            voice=self._voice,
            input=input_text,
            response_format="pcm",
        )
        if self._instructions:
            if self._style_in_prompt:
                # Prepend the style direction to the spoken text for Gemini.
                kwargs["input"] = f"{self._instructions}\n\n{text}"
            else:
                kwargs["instructions"] = self._instructions

        for attempt in range(2):
            try:
                response = self._client.audio.speech.create(**kwargs)
                return self._pcm_to_wav(response.read())
            except Exception as e:
                err = str(e)
                if _is_quota_exhausted(err):
                    raise QuotaExhaustedError(
                        f"OpenRouter TTS quota/spending cap exhausted: {err[:120]}"
                    )
                if attempt == 0 and _is_rate_limit(err):
                    logger.warning(f"OpenRouter TTS rate limit, retrying in {_RETRY_BASE_DELAY}s: {err[:80]}")
                    time.sleep(_RETRY_BASE_DELAY)
                    continue
                raise RuntimeError(f"OpenRouter TTS failed: {err[:120]}")

        raise RuntimeError("OpenRouter TTS: exhausted retries")

    def _pcm_to_wav(self, pcm: bytes) -> bytes:
        """Wrap raw 24kHz 16-bit mono PCM bytes in a WAV header."""
        if not pcm:
            raise RuntimeError("Empty audio response from OpenRouter TTS")
        buf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        buf.close()
        try:
            with wave.open(buf.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self._PCM_SAMPLE_RATE)
                wf.writeframes(pcm)
            with open(buf.name, "rb") as f:
                return f.read()
        finally:
            try:
                os.remove(buf.name)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# ElevenLabs TTS provider
# ---------------------------------------------------------------------------

class ElevenLabsTTSProvider(TTSProvider):
    """
    TTS via the ElevenLabs text-to-speech API.

    - Uses `eleven_multilingual_v2` by default, which handles Spanish well; the
      Rioplatense radio feel comes from the chosen voice (a female Argentine
      voice) plus voice settings, since v2 has no free-text style field.
    - Requests raw PCM (24kHz 16-bit mono) and wraps each chunk in a WAV header
      so chunks concatenate cleanly via soundfile.
    - max_chunk_chars keeps requests modest for reliable pacing; longer scripts
      are split at story/sentence boundaries and concatenated.
    """

    name = "ElevenLabs"
    max_chunk_chars = 2500
    _PCM_SAMPLE_RATE = 24000
    _BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"

    def __init__(
        self,
        api_key: str,
        voice_id: str,
        model_id: str = "eleven_multilingual_v2",
        voice_settings: dict | None = None,
    ):
        self._api_key = api_key
        self._voice_id = voice_id
        self._model_id = model_id
        self._voice_settings = voice_settings or {
            "stability": 0.45,
            "similarity_boost": 0.8,
            "style": 0.0,
            "use_speaker_boost": True,
        }

    def synthesize(self, text: str) -> bytes:
        sub_chunks = self._split_text(text)
        wav_parts = [self._call_api(s) for s in sub_chunks]
        if len(wav_parts) == 1:
            return wav_parts[0]
        return self._concat_wavs(wav_parts)

    def _call_api(self, text: str) -> bytes:
        import json as _json
        from urllib.request import Request, urlopen
        from urllib.error import HTTPError

        url = f"{self._BASE_URL}/{self._voice_id}?output_format=pcm_24000"
        payload = _json.dumps({
            "text": text,
            "model_id": self._model_id,
            "voice_settings": self._voice_settings,
        }).encode()

        for attempt in range(2):
            try:
                req = Request(
                    url,
                    data=payload,
                    headers={"xi-api-key": self._api_key, "Content-Type": "application/json"},
                )
                with urlopen(req, timeout=120) as resp:
                    return self._pcm_to_wav(resp.read())
            except HTTPError as e:
                body = e.read().decode(errors="replace")
                if e.code == 429 and attempt == 0:
                    logger.warning(f"ElevenLabs rate limit, retrying in {_RETRY_BASE_DELAY}s")
                    time.sleep(_RETRY_BASE_DELAY)
                    continue
                # ElevenLabs returns 401 with code "quota_exceeded" when the
                # credit balance is exhausted — classify that as a quota error
                # (checked before the generic 401/403 auth branch) so the
                # AudioMaker can fall back to another TTS provider.
                if e.code == 402 or "quota" in body.lower():
                    raise QuotaExhaustedError(f"ElevenLabs quota exhausted: {body[:160]}")
                if e.code in (401, 403):
                    raise RuntimeError(f"ElevenLabs auth error ({e.code}): {body[:160]}")
                raise RuntimeError(f"ElevenLabs TTS failed ({e.code}): {body[:160]}")
            except Exception as e:
                if attempt == 0:
                    time.sleep(_RETRY_BASE_DELAY)
                    continue
                raise RuntimeError(f"ElevenLabs TTS failed: {str(e)[:160]}")
        raise RuntimeError("ElevenLabs TTS: exhausted retries")

    def _pcm_to_wav(self, pcm: bytes) -> bytes:
        if not pcm:
            raise RuntimeError("Empty audio response from ElevenLabs TTS")
        buf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        buf.close()
        try:
            with wave.open(buf.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self._PCM_SAMPLE_RATE)
                wf.writeframes(pcm)
            with open(buf.name, "rb") as f:
                return f.read()
        finally:
            try:
                os.remove(buf.name)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# AudioMaker — orchestrates chunking, parallel synthesis, concat, MP3
# ---------------------------------------------------------------------------

class AudioMaker:
    """
    Orchestrates TTS generation using OpenRouter as the only provider
    (model/voice configured via config.yaml; default Gemini Flash TTS).

    On QuotaExhaustedError or unrecoverable failure, the briefing run
    aborts the audio stage but the rest of the pipeline (PDF + email)
    still completes.
    """

    def __init__(
        self,
        model: str = "google/gemini-3.1-flash-tts-preview",
        voice: str = "Aoede",
        system_instruction: str = (
            "Hablá en español rioplatense neutro, con el ritmo y la cadencia "
            "de un conductor de radio informativa de Buenos Aires. "
            "El tono es cálido, claro y profesional. Ritmo ágil y constante."
        ),
        backend: str | None = None,
        elevenlabs_voice: str = "4wDRKlxcHNOFO5kBvE81",  # "Melisa" — female, Argentine
        elevenlabs_model: str = "eleven_multilingual_v2",
        elevenlabs_voice_settings: dict | None = None,
    ):
        backend = (backend or os.getenv("TTS_BACKEND") or "openrouter").strip().lower()

        providers: list[TTSProvider] = []

        if backend == "elevenlabs":
            api_key = os.getenv("ELEVENLABS_API_KEY")
            if not api_key:
                raise ValueError("ELEVENLABS_API_KEY not set (required for TTS_BACKEND=elevenlabs)")
            providers.append(ElevenLabsTTSProvider(
                api_key=api_key,
                voice_id=elevenlabs_voice,
                model_id=elevenlabs_model,
                voice_settings=elevenlabs_voice_settings,
            ))
            # Resilience: if ElevenLabs runs out of credits mid-run, fall back
            # to OpenRouter TTS so the briefing still ships with audio.
            openrouter_key = os.getenv("OPENROUTER_API_KEY")
            if openrouter_key:
                try:
                    providers.append(OpenRouterTTSProvider(
                        model=model, voice=voice, instructions=system_instruction, api_key=openrouter_key,
                    ))
                except ImportError:
                    pass
        else:
            openrouter_key = os.getenv("OPENROUTER_API_KEY")
            if not openrouter_key:
                raise ValueError("OPENROUTER_API_KEY not set")
            try:
                providers.append(OpenRouterTTSProvider(
                    model=model,
                    voice=voice,
                    instructions=system_instruction,
                    api_key=openrouter_key,
                ))
            except ImportError:
                logger.error("openai package is not installed. Run: uv add openai")
                raise

        self._providers: list[TTSProvider] = providers
        self._providers_lock = threading.Lock()

    def generate_audio(self, text: str, output_path: str) -> str | None:
        """
        Splits the radio script into semantic chunks, synthesizes each in
        parallel, concatenates into a WAV, converts to MP3.
        output_path should end in .wav.
        """
        chunks = self._split_into_chunks(text)
        logger.info(
            f"Generating audio in {len(chunks)} chunk(s) (providers: "
            f"{', '.join(p.name for p in self._providers)}) → {output_path}"
        )

        results: dict[int, bytes] = {}
        with ThreadPoolExecutor(max_workers=min(len(chunks), _MAX_WORKERS)) as pool:
            futures = {pool.submit(self._synthesize, chunk): i for i, chunk in enumerate(chunks)}
            for future in as_completed(futures):
                i = futures[future]
                wav = future.result()
                if wav is None:
                    logger.error(f"Chunk {i + 1} failed, aborting.")
                    return None
                logger.info(f"  Chunk {i + 1}/{len(chunks)} done.")
                results[i] = wav

        tmp_wavs: list[str] = []
        try:
            for i in range(len(chunks)):
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.write(results[i])
                tmp.close()
                tmp_wavs.append(tmp.name)

            if len(tmp_wavs) == 1:
                import shutil
                shutil.copy(tmp_wavs[0], output_path)
            else:
                self._concat_wavs(tmp_wavs, output_path, chunk_texts=chunks)

        finally:
            for p in tmp_wavs:
                try:
                    os.remove(p)
                except OSError:
                    pass

        # Convert WAV → MP3 (64kbps mono)
        mp3_path = output_path.replace(".wav", ".mp3")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", output_path, "-b:a", "64k", "-ac", "1", mp3_path],
                check=True,
                capture_output=True,
            )
            os.remove(output_path)
            logger.info(f"Audio saved → {mp3_path}")
            return mp3_path
        except subprocess.CalledProcessError as e:
            stderr = e.stderr.decode(errors="replace").strip() if e.stderr else ""
            logger.error(f"MP3 conversion failed (exit {e.returncode}), keeping WAV. ffmpeg stderr: {stderr[:300]}")
            return output_path
        except Exception as e:
            logger.error(f"MP3 conversion failed (keeping WAV): {e}")
            return output_path

    def _synthesize(self, text: str) -> bytes | None:
        """Try each active provider in order. On QuotaExhaustedError, remove and try next."""
        while True:
            with self._providers_lock:
                providers = list(self._providers)

            if not providers:
                logger.error("All TTS providers exhausted.")
                return None

            provider = providers[0]
            try:
                return provider.synthesize(text)
            except QuotaExhaustedError as e:
                logger.warning(f"{provider.name} quota exhausted — removing from pool. {e}")
                with self._providers_lock:
                    if self._providers and self._providers[0].name == provider.name:
                        self._providers.pop(0)
                        if self._providers:
                            logger.info(f"Switching to {self._providers[0].name} for remaining chunks.")
                # retry loop with next provider
            except Exception as e:
                logger.error(f"{provider.name} TTS error: {e}")
                return None

    @staticmethod
    def _is_section_header_chunk(text: str) -> bool:
        """True for a short standalone line (category announcement), not a story block."""
        t = (text or "").strip()
        return bool(t) and len(t) <= 100 and "\n" not in t

    @staticmethod
    def _silence_frames(sample_rate: int, like, gap_ms: int = 500):
        """Return a ~gap_ms silence array matching `like`'s dtype/channels."""
        import numpy as np

        n = max(1, int(sample_rate * gap_ms / 1000.0))
        if getattr(like, "ndim", 1) > 1:
            return np.zeros((n, like.shape[1]), dtype=like.dtype)
        return np.zeros(n, dtype=like.dtype)

    @staticmethod
    def _concat_wavs(
        wav_paths: list[str],
        output_path: str,
        chunk_texts: list[str] | None = None,
        header_gap_ms: int = 500,
        quote_gap_ms: int = QUOTE_LEAD_IN_MS,
    ):
        """Concatenate WAV files using soundfile + numpy (handles non-standard headers).

        When `chunk_texts` is provided, a short pause is inserted after each
        category-header chunk so section announcements don't run into the
        following story. The frase del día gets a longer pause *before* its
        intro ("Para cerrar, la frase del día:").
        """
        import numpy as np
        import soundfile as sf

        all_frames = []
        sample_rate = None
        for i, path in enumerate(wav_paths):
            data, sr = sf.read(path, dtype="int16", always_2d=False)
            if sample_rate is None:
                sample_rate = sr
            starts_quote = bool(
                chunk_texts
                and i > 0
                and i < len(chunk_texts)
                and is_quote_intro(chunk_texts[i])
            )
            if starts_quote and quote_gap_ms > 0:
                all_frames.append(
                    AudioMaker._silence_frames(sample_rate, data, gap_ms=quote_gap_ms)
                )
            all_frames.append(data)
            is_header = bool(
                chunk_texts
                and i < len(wav_paths) - 1
                and i < len(chunk_texts)
                and AudioMaker._is_section_header_chunk(chunk_texts[i])
            )
            if is_header and header_gap_ms > 0:
                all_frames.append(
                    AudioMaker._silence_frames(sample_rate, data, gap_ms=header_gap_ms)
                )
        combined = np.concatenate(all_frames)
        sf.write(output_path, combined, sample_rate, subtype="PCM_16")

    @staticmethod
    def _split_into_chunks(text: str) -> list[str]:
        """
        Groups paragraphs into semantic chunks:
        - intro   → first paragraph, own chunk
        - category header → own chunk
        - story   → headline + body, paired 2 stories per chunk to halve API calls
        - frase del día → intro line and quote, each its own chunk (never glued
          onto the previous story, so the lead-in pause stays in front of it)
        - outro   → last paragraph, own chunk
        """
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        if len(paragraphs) <= 2:
            return paragraphs

        last_idx = len(paragraphs) - 1
        # The closing quote sits immediately before the sign-off. Pull it out
        # before story pairing so a long quote is not absorbed as story body.
        quote_start = last_idx
        if last_idx >= 1 and is_quote_intro(paragraphs[last_idx - 1]):
            quote_start = last_idx - 1
        elif last_idx >= 2 and is_quote_intro(paragraphs[last_idx - 2]):
            quote_start = last_idx - 2

        chunks = [paragraphs[0]]  # intro
        i = 1

        while i < quote_start:
            para = paragraphs[i]
            if len(para) <= 100 and i + 1 < quote_start:
                next_para = paragraphs[i + 1]
                if len(next_para) <= 100:
                    # Both short → category header, own chunk
                    chunks.append(para)
                    i += 1
                else:
                    # Headline + body → story; try to pair with next story
                    story = para + "\n\n" + next_para
                    i += 2
                    if (i + 1 < quote_start
                            and len(paragraphs[i]) <= 100
                            and len(paragraphs[i + 1]) > 100):
                        story += "\n\n" + paragraphs[i] + "\n\n" + paragraphs[i + 1]
                        i += 2
                    chunks.append(story)
            else:
                chunks.append(para)
                i += 1

        while i <= last_idx:
            chunks.append(paragraphs[i])  # quote intro, quote, then outro
            i += 1
        return chunks
