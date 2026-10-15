import os
import re
import subprocess
import tempfile
import time
import wave
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.core.daily_quote import (
    is_quote_intro,
    is_standalone_quote_lead_in,
    merge_lead_in_and_quote,
    rephrase_legacy_quote_chunk,
    reword_closing_quote,
    word_moderation_stem,
)

logger = logging.getLogger("news_briefing")

# Beat before the frase del día (lead-in and quotation in one chunk), longer
# than a section-header gap so the close doesn't run into the last story.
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


# HTTP statuses that mean "this text was refused", not auth, quota, or rate limit.
# OpenRouter reports content moderation as 400.
_CONTENT_REJECTION_STATUSES = frozenset({400, 422, 451})

_MODERATION_MARKERS = (
    "moderation",
    "content policy",
    "content_policy",
    "content-policy",
    "content filter",
    "content_filter",
    "content-filter",
    "safety filter",
    "safety system",
    "flagged",
    "prohibited",
    "policy violation",
    "responsibleai",
)

# Spoken stand-ins for the retry after a moderation block. Keys are
# MODERATION_SENSITIVE_STEMS; the audio stage uses these only on the second try.
_STEM_REPLACEMENTS = {
    "suicid": "angustia",
    "asesin": "ataque",
    "homicid": "crimen",
    "cadaver": "cuerpo",
    "genocid": "tragedia",
    "masacr": "tragedia",
    "tortur": "dolor",
    "sangr": "herida",
    "muert": "final",
    "morir": "partir",
    "matar": "dañar",
    "mata": "daña",
    "muer": "parte",
    "muri": "perdió",
    "vivid": "plena",
    "vivir": "seguir",
    "vivi": "siguió",
    "vida": "existencia",
    "viv": "seguir",
}

_LETTER_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


class ContentRejectedError(RuntimeError):
    """The provider refused this text (content moderation or HTTP 400)."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _is_content_rejection(message: str, status_code: int | None = None) -> bool:
    """True for moderation blocks and 400-class refusals of this text.

    Auth (401/403 without a moderation marker), quota (402), not-found (404),
    and rate limit (429) stay on their existing paths. Other failures,
    including 5xx, are not content rejections.
    """
    text = (message or "").lower()
    if status_code is None:
        match = re.search(r"error code:\s*(\d{3})", text)
        if match:
            status_code = int(match.group(1))
    moderated = any(marker in text for marker in _MODERATION_MARKERS)
    if status_code in (401, 402, 404, 429):
        return False
    if status_code == 403:
        return moderated
    if moderated:
        return True
    return status_code in _CONTENT_REJECTION_STATUSES


def _status_code_of(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def _apply_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def sanitize_tts_text(text: str) -> str:
    """Lightly rewrite moderation-sensitive words so a retry can still be spoken.

    Unrelated words are left as they are ("olvidar", "matemática"). If nothing
    matches, the original text is returned and the caller retries it unchanged.
    """
    if not text:
        return text

    def _sub(match: re.Match) -> str:
        word = match.group(0)
        stem = word_moderation_stem(word)
        if not stem:
            return word
        return _apply_case(word, _STEM_REPLACEMENTS.get(stem, "eso"))

    return _LETTER_WORD.sub(_sub, text)


def _quote_section_indexes(chunks: list[str]) -> set[int]:
    """Intro line plus the spoken quote, when the script has a frase del día.

    The quote body is the following chunk when that chunk is its own
    guillemet line. When the intro and the quote share a chunk, only that
    chunk is marked — dropping it already drops both.
    """
    indexes: set[int] = set()
    for i, chunk in enumerate(chunks):
        if not is_quote_intro(chunk):
            continue
        indexes.add(i)
        nxt = i + 1
        if nxt < len(chunks) and (chunks[nxt] or "").lstrip().startswith("«"):
            indexes.add(nxt)
    return indexes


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
                    ) from e
                if attempt == 0 and _is_rate_limit(err):
                    logger.warning(f"OpenRouter TTS rate limit, retrying in {_RETRY_BASE_DELAY}s: {err[:80]}")
                    time.sleep(_RETRY_BASE_DELAY)
                    continue
                status = _status_code_of(e)
                if _is_content_rejection(err, status):
                    # One sanitized retry lives in AudioMaker, not here.
                    raise ContentRejectedError(
                        f"OpenRouter TTS rejected text: {err[:200]}",
                        status_code=status,
                    ) from e
                raise RuntimeError(f"OpenRouter TTS failed: {err[:120]}") from e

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
                    raise QuotaExhaustedError(f"ElevenLabs quota exhausted: {body[:160]}") from e
                if _is_content_rejection(body, e.code):
                    raise ContentRejectedError(
                        f"ElevenLabs TTS rejected text ({e.code}): {body[:160]}",
                        status_code=e.code,
                    ) from e
                if e.code in (401, 403):
                    raise RuntimeError(f"ElevenLabs auth error ({e.code}): {body[:160]}") from e
                raise RuntimeError(f"ElevenLabs TTS failed ({e.code}): {body[:160]}") from e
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

    A chunk rejected by content moderation (HTTP 400, including
    PROHIBITED_CONTENT) is retried once. News chunks get a light sanitizing
    pass when they contain a sensitive word. The frase del día is a single
    chunk — lead-in and quotation together — and its retry only rewords the
    lead-in, leaving the quotation verbatim. If the provider still refuses
    the chunk, it is left out and the rest of the briefing is synthesized.
    Quota exhaustion and any other failure still abort the audio stage; PDF
    and email continue either way.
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
        skipped: set[int] = set()
        # The frase del día is one chunk. A block retries once with another
        # lead-in; the quotation is not paraphrased. A second block drops
        # that chunk. News chunks still get the stem-sanitizing retry.
        quote_indexes = _quote_section_indexes(chunks)
        with ThreadPoolExecutor(max_workers=min(len(chunks), _MAX_WORKERS)) as pool:
            futures = {
                pool.submit(self._synthesize, chunk, i not in quote_indexes): i
                for i, chunk in enumerate(chunks)
            }
            for future in as_completed(futures):
                i = futures[future]
                try:
                    wav = future.result()
                except ContentRejectedError as err:
                    preview = " ".join(chunks[i].split())[:100]
                    logger.warning(
                        f"Chunk {i + 1}/{len(chunks)} blocked by TTS moderation after one retry; "
                        f"skipping. {preview} | {str(err)[:160]}"
                    )
                    skipped.add(i)
                    continue
                if wav is None:
                    logger.error(f"Chunk {i + 1} failed, aborting.")
                    return None
                logger.info(f"  Chunk {i + 1}/{len(chunks)} done.")
                results[i] = wav

        omit = set(skipped)
        if omit & quote_indexes:
            logger.warning(
                "Omitting the frase del día (intro and quote) because TTS moderation blocked it."
            )
            omit |= quote_indexes
        keep = [i for i in range(len(chunks)) if i not in omit]
        if not keep or any(i not in results for i in keep):
            logger.error("No speakable TTS chunks left after moderation skips; aborting audio.")
            return None
        kept_chunks = [chunks[i] for i in keep]

        tmp_wavs: list[str] = []
        try:
            for i in keep:
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.write(results[i])
                tmp.close()
                tmp_wavs.append(tmp.name)

            if len(tmp_wavs) == 1:
                import shutil
                shutil.copy(tmp_wavs[0], output_path)
            else:
                self._concat_wavs(tmp_wavs, output_path, chunk_texts=kept_chunks)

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

    def _synthesize(self, text: str, sanitize: bool = True) -> bytes | None:
        """Synthesize one chunk. Moderation blocks get one retry.

        When ``sanitize`` is set, the retry softens moderation-sensitive
        words. The frase del día passes ``sanitize=False``: the retry
        rewords the lead-in and keeps the quotation. ``ContentRejectedError``
        propagates when the retry is also refused. Any other failure
        returns None and aborts the briefing.
        """
        try:
            return self._synthesize_once(text)
        except ContentRejectedError as err:
            if sanitize:
                retry_text = sanitize_tts_text(text)
                how = "sanitized text" if retry_text != text else "the same text"
            else:
                retry_text = reword_closing_quote(text)
                how = "a reworded lead-in" if retry_text != text else "the same text"
            logger.warning(
                f"TTS rejected a chunk (moderation/4xx); retrying once with {how}. "
                f"{str(err)[:180]}"
            )
            return self._synthesize_once(retry_text)

    def _synthesize_once(self, text: str) -> bytes | None:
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
            except ContentRejectedError:
                raise
            except Exception as e:
                if _is_content_rejection(str(e), _status_code_of(e)):
                    raise ContentRejectedError(str(e), status_code=_status_code_of(e)) from e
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
        following story. The frase del día gets a longer pause *before* the
        chunk that carries the lead-in and the quotation together.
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
                and not is_quote_intro(chunk_texts[i])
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
        - frase del día → lead-in and quotation in one chunk (never the lead-in
          alone, and never glued onto the previous story, so the 800 ms pause
          stays in front of it)
        - outro   → last paragraph, own chunk
        """
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        if len(paragraphs) <= 2:
            return _finalize_quote_chunks(paragraphs)

        last_idx = len(paragraphs) - 1
        # The closing quote sits immediately before the sign-off. Pull it out
        # before story pairing so a long quote is not absorbed as story body.
        quote_start = last_idx
        if is_quote_intro(paragraphs[last_idx]):
            quote_start = last_idx
        elif last_idx >= 1 and is_quote_intro(paragraphs[last_idx - 1]):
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
            chunks.append(paragraphs[i])  # quote, then outro
            i += 1
        return _finalize_quote_chunks(chunks)


def _finalize_quote_chunks(chunks: list[str]) -> list[str]:
    """One chunk for the close. A bare lead-in is merged or dropped.

    OpenRouter rejects the standalone line "Para cerrar, la frase del día:"
    as PROHIBITED_CONTENT. That chunk is never returned.
    """
    finalized: list[str] = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if is_standalone_quote_lead_in(chunk):
            nxt = chunks[i + 1] if i + 1 < len(chunks) else ""
            if "«" in (nxt or ""):
                finalized.append(merge_lead_in_and_quote(chunk, nxt))
                i += 2
                continue
            logger.warning(
                "Dropping a standalone frase-del-día lead-in; TTS blocks that chunk."
            )
            i += 1
            continue
        finalized.append(rephrase_legacy_quote_chunk(chunk))
        i += 1
    return finalized
