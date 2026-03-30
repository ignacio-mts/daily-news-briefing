import os
import re
import subprocess
import tempfile
import time
import wave
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger("news_briefing")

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
# Gemini TTS provider
# ---------------------------------------------------------------------------

class GeminiTTSProvider(TTSProvider):
    """
    Gemini TTS via google-genai SDK.

    - System instruction is prepended to text (Gemini TTS doesn't have a
      dedicated system_instruction field for audio modality).
    - Returns raw 24kHz 16-bit mono PCM, wrapped in a WAV header internally.
    - max_chunk_chars = None: Gemini handles long text natively, no splitting needed.
    - Raises QuotaExhaustedError on daily quota / spending cap (non-recoverable).
    """

    name = "Gemini"
    max_chunk_chars = None

    def __init__(self, model: str, voice: str, system_instruction: str, api_key: str):
        from google import genai
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._voice = voice
        self._system_instruction = system_instruction

    def synthesize(self, text: str) -> bytes:
        from google.genai import types

        styled_text = f"{self._system_instruction}\n\n{text}"

        for attempt in range(2):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=styled_text,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=self._voice
                                )
                            )
                        ),
                    ),
                )
                pcm = (
                    response.candidates
                    and response.candidates[0].content
                    and response.candidates[0].content.parts
                    and response.candidates[0].content.parts[0].inline_data
                    and response.candidates[0].content.parts[0].inline_data.data
                )
                if not pcm:
                    raise RuntimeError("Empty audio response from Gemini TTS")
                return self._pcm_to_wav(pcm)

            except Exception as e:
                err = str(e)
                if any(code in err for code in ("INVALID_ARGUMENT", "API_KEY", "PERMISSION_DENIED")):
                    raise RuntimeError(f"Gemini TTS non-retryable error: {err[:120]}")

                if _is_rate_limit(err):
                    if _is_quota_exhausted(err):
                        raise QuotaExhaustedError(
                            f"Gemini TTS quota/spending cap exhausted: {err[:120]}"
                        )
                    # RPM limit — retry once
                    if attempt == 0:
                        delay = _RETRY_BASE_DELAY
                        logger.warning(f"Gemini RPM limit, retrying in {delay}s")
                        time.sleep(delay)
                        continue
                    raise RuntimeError(f"Gemini TTS rate limited: {err[:80]}")

                if attempt == 0:
                    logger.warning(f"Gemini TTS transient error, retrying in {_RETRY_BASE_DELAY}s: {err[:80]}")
                    time.sleep(_RETRY_BASE_DELAY)
                    continue
                raise RuntimeError(f"Gemini TTS failed: {err[:120]}")

        raise RuntimeError("Gemini TTS: exhausted retries")

    @staticmethod
    def _pcm_to_wav(pcm: bytes) -> bytes:
        """Wrap raw 24kHz 16-bit mono PCM bytes in a WAV header."""
        buf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        buf.close()
        try:
            with wave.open(buf.name, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(pcm)
            with open(buf.name, "rb") as f:
                return f.read()
        finally:
            try:
                os.remove(buf.name)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# OpenAI TTS provider
# ---------------------------------------------------------------------------

class OpenAITTSProvider(TTSProvider):
    """
    OpenAI TTS via openai SDK.

    - gpt-4o-mini-tts supports the `instructions` parameter for style/accent.
    - max_chunk_chars = 4096 (OpenAI hard limit per request).
    - Splits at news-story boundaries first, then sentences, then words.
    - All sub-chunks are synthesized and concatenated within synthesize().
    """

    name = "OpenAI"
    max_chunk_chars = 4096

    def __init__(self, model: str, voice: str, instructions: str, api_key: str):
        import openai
        self._client = openai.OpenAI(api_key=api_key)
        self._model = model
        self._voice = voice
        self._instructions = instructions
        self._supports_instructions = "gpt-4o" in model

    def synthesize(self, text: str) -> bytes:
        sub_chunks = self._split_text(text)
        wav_parts: list[bytes] = []

        for sub in sub_chunks:
            wav_parts.append(self._call_api(sub))

        if len(wav_parts) == 1:
            return wav_parts[0]
        return self._concat_wavs(wav_parts)

    def _call_api(self, text: str) -> bytes:
        kwargs: dict = dict(
            model=self._model,
            voice=self._voice,
            input=text,
            response_format="wav",
        )
        if self._supports_instructions and self._instructions:
            kwargs["instructions"] = self._instructions

        for attempt in range(2):
            try:
                response = self._client.audio.speech.create(**kwargs)
                return response.read()
            except Exception as e:
                err = str(e)
                if attempt == 0 and _is_rate_limit(err):
                    logger.warning(f"OpenAI TTS rate limit, retrying in 5s: {err[:80]}")
                    time.sleep(5)
                    continue
                raise RuntimeError(f"OpenAI TTS failed: {err[:120]}")

        raise RuntimeError("OpenAI TTS: exhausted retries")


# ---------------------------------------------------------------------------
# AudioMaker — orchestrates chunking, parallel synthesis, concat, MP3
# ---------------------------------------------------------------------------

class AudioMaker:
    """
    Orchestrates TTS generation across one or more providers.

    Primary provider: Gemini TTS.
    Fallback provider: OpenAI TTS (when OPENAI_API_KEY is set).

    On QuotaExhaustedError from any provider, that provider is removed from
    the active list and remaining chunks route to the next available provider.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-pro-preview-tts",
        voice: str = "Aoede",
        system_instruction: str = (
            "Hablá en español rioplatense neutro, con el ritmo y la cadencia "
            "de un conductor de radio informativa de Buenos Aires. "
            "El tono es cálido, claro y profesional. Ritmo ágil y constante. "
            "Pronunciá las eses con suavidad, sin silbido ni énfasis. "
            "Sonido limpio y seco, sin eco ni reverberación."
        ),
        openai_model: str = "gpt-4o-mini-tts",
        openai_voice: str = "nova",
        openai_instructions: str = (
            "Hablá en español rioplatense argentino, con el ritmo y la cadencia "
            "de un conductor de radio informativa de Buenos Aires. "
            "El tono es cálido, claro y profesional. Ritmo ágil y constante."
        ),
        openai_max_chunk_chars: int = 4096,
    ):
        google_key = os.getenv("GOOGLE_API_KEY")
        if not google_key:
            raise ValueError("GOOGLE_API_KEY not set")

        try:
            gemini = GeminiTTSProvider(
                model=model,
                voice=voice,
                system_instruction=system_instruction,
                api_key=google_key,
            )
        except ImportError:
            logger.error("google-genai is not installed. Run: uv add google-genai")
            raise

        self._providers: list[TTSProvider] = [gemini]
        self._providers_lock = threading.Lock()

        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            try:
                oai = OpenAITTSProvider(
                    model=openai_model,
                    voice=openai_voice,
                    instructions=openai_instructions,
                    api_key=openai_key,
                )
                oai.max_chunk_chars = openai_max_chunk_chars
                self._providers.append(oai)
                logger.info("OpenAI TTS fallback enabled.")
            except ImportError:
                logger.warning("openai package not available — TTS fallback disabled.")
        else:
            logger.debug("OPENAI_API_KEY not set — TTS fallback disabled.")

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
                self._concat_wavs(tmp_wavs, output_path)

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
    def _concat_wavs(wav_paths: list[str], output_path: str):
        """Concatenate WAV files using soundfile + numpy (handles non-standard headers)."""
        import numpy as np
        import soundfile as sf

        all_frames = []
        sample_rate = None
        for path in wav_paths:
            data, sr = sf.read(path, dtype="int16", always_2d=False)
            if sample_rate is None:
                sample_rate = sr
            all_frames.append(data)
        combined = np.concatenate(all_frames)
        sf.write(output_path, combined, sample_rate, subtype="PCM_16")

    @staticmethod
    def _split_into_chunks(text: str) -> list[str]:
        """
        Groups paragraphs into semantic chunks:
        - intro   → first paragraph, own chunk
        - category header → own chunk
        - story   → headline + body, paired 2 stories per chunk to halve API calls
        - outro   → last paragraph, own chunk
        """
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        if len(paragraphs) <= 2:
            return paragraphs

        chunks = [paragraphs[0]]  # intro
        i = 1
        last_idx = len(paragraphs) - 1

        while i < last_idx:
            para = paragraphs[i]
            if len(para) <= 100 and i + 1 < last_idx:
                next_para = paragraphs[i + 1]
                if len(next_para) <= 100:
                    # Both short → category header, own chunk
                    chunks.append(para)
                    i += 1
                else:
                    # Headline + body → story; try to pair with next story
                    story = para + "\n\n" + next_para
                    i += 2
                    if (i + 1 < last_idx
                            and len(paragraphs[i]) <= 100
                            and len(paragraphs[i + 1]) > 100):
                        story += "\n\n" + paragraphs[i] + "\n\n" + paragraphs[i + 1]
                        i += 2
                    chunks.append(story)
            else:
                chunks.append(para)
                i += 1

        chunks.append(paragraphs[last_idx])  # outro
        return chunks
