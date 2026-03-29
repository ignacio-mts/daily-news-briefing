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

# One paragraph per chunk — prevents the TTS engine from accelerating at the
# end of large blocks. Chunks are synthesized in parallel and concatenated.
_MAX_RETRIES = 2  # reduced — daily quota errors don't benefit from retries
_RETRY_BASE_DELAY = 3  # seconds
_MAX_WORKERS = 2  # gemini-2.5-flash-tts quota is 10 RPM; keep well below to avoid 429s

# OpenAI TTS hard limit per request
_OPENAI_MAX_CHARS = 4096

# OpenAI TTS reads text verbatim — no style instructions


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


class AudioMaker:
    """
    Handles Text-To-Speech generation using Gemini TTS (primary) and
    OpenAI TTS (fallback). Outputs a 24kHz mono 16-bit WAV file.

    If Gemini hits a daily quota or spending cap error, all remaining chunks
    are routed to OpenAI automatically.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash-preview-tts",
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
        openai_max_chunk_chars: int = _OPENAI_MAX_CHARS,
    ):
        # --- Gemini setup ---
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        try:
            from google import genai
            self._gemini_client = genai.Client(api_key=api_key)
        except ImportError:
            logger.error("google-genai is not installed. Run: uv add google-genai")
            raise

        self.model = model
        self.voice = voice
        self.system_instruction = system_instruction

        # Thread-safe flag: disabled once daily quota / spending cap is hit
        self._gemini_available = True
        self._gemini_lock = threading.Lock()

        # --- OpenAI setup (optional fallback) ---
        self._openai_client = None
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            try:
                import openai
                self._openai_client = openai.OpenAI(api_key=openai_key)
                self.openai_model = openai_model
                self.openai_voice = openai_voice
                self.openai_instructions = openai_instructions
                self.openai_max_chunk_chars = openai_max_chunk_chars
                logger.info("OpenAI TTS fallback enabled.")
            except ImportError:
                logger.warning("openai package not available — TTS fallback disabled.")
        else:
            logger.debug("OPENAI_API_KEY not set — TTS fallback disabled.")

    def generate_audio(self, text: str, output_path: str) -> str | None:
        """
        Synthesizes audio chunks in parallel, merges with ffmpeg,
        converts to MP3.
        output_path should end in .wav.
        """
        chunks = self._split_into_chunks(text)
        logger.info(
            f"Generating audio in {len(chunks)} chunk(s) in parallel "
            f"(voice={self.voice}, model={self.model}) → {output_path}"
        )

        # results: {index: (audio_bytes, is_raw_pcm)}
        results: dict[int, tuple[bytes, bool]] = {}
        with ThreadPoolExecutor(max_workers=min(len(chunks), _MAX_WORKERS)) as pool:
            futures = {pool.submit(self._synthesize, chunk): i for i, chunk in enumerate(chunks)}
            for future in as_completed(futures):
                i = futures[future]
                result = future.result()
                if result is None:
                    logger.error(f"Chunk {i + 1} failed, aborting.")
                    return None
                logger.info(f"  Chunk {i + 1}/{len(chunks)} done.")
                results[i] = result

        tmp_wavs: list[str] = []
        try:
            for i in range(len(chunks)):
                audio_bytes, is_raw_pcm = results[i]
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.close()
                self._write_chunk_wav(audio_bytes, tmp.name, is_raw_pcm=is_raw_pcm)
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

        # Convert WAV → MP3 (64kbps mono) and remove the WAV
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

    def _synthesize(self, text: str) -> tuple[bytes, bool] | None:
        """
        Dispatch to Gemini (primary) or OpenAI (fallback).
        Returns (audio_bytes, is_raw_pcm) or None on failure.
        """
        with self._gemini_lock:
            use_gemini = self._gemini_available

        if use_gemini:
            result = self._synthesize_gemini(text)
            if result is not None:
                return result, True  # Gemini → raw PCM

        # Fall through to OpenAI (either Gemini failed or quota exhausted)
        if self._openai_client is None:
            logger.error("No TTS fallback available (OPENAI_API_KEY not set).")
            return None
        result = self._synthesize_openai(text)
        if result is not None:
            return result, False  # OpenAI → complete WAV bytes
        return None

    def _synthesize_gemini(self, text: str) -> bytes | None:
        """
        Calls the Gemini TTS API. Returns raw PCM bytes or None.
        On daily quota / spending cap: marks Gemini as unavailable for this run.
        On RPM rate limit: retries once with short backoff, then returns None.
        """
        from google.genai import types

        styled_text = f"{self.system_instruction}\n\n{text}"

        for attempt in range(_MAX_RETRIES):
            try:
                response = self._gemini_client.models.generate_content(
                    model=self.model,
                    contents=styled_text,
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=self.voice
                                )
                            )
                        ),
                    ),
                )
                data = (
                    response.candidates
                    and response.candidates[0].content
                    and response.candidates[0].content.parts
                    and response.candidates[0].content.parts[0].inline_data
                    and response.candidates[0].content.parts[0].inline_data.data
                )
                if not data:
                    raise RuntimeError("Empty audio response from Gemini TTS")
                return data

            except Exception as e:
                err = str(e)
                non_retryable = any(code in err for code in ("INVALID_ARGUMENT", "API_KEY", "PERMISSION_DENIED"))
                if non_retryable:
                    logger.error(f"Gemini TTS non-retryable error: {err[:120]}")
                    return None

                if _is_rate_limit(err):
                    if _is_quota_exhausted(err):
                        logger.warning(
                            "Gemini TTS quota/spending cap exhausted — switching to OpenAI for all remaining chunks."
                        )
                        with self._gemini_lock:
                            self._gemini_available = False
                        return None  # immediately fall back, no retries
                    else:
                        # RPM rate limit — short wait, retry once
                        if attempt < _MAX_RETRIES - 1:
                            delay = _RETRY_BASE_DELAY * (2 ** attempt)
                            logger.warning(f"Gemini TTS RPM limit, retrying in {delay}s (attempt {attempt+1}/{_MAX_RETRIES})")
                            time.sleep(delay)
                        else:
                            logger.error(f"Gemini TTS rate limited, giving up: {err[:80]}")
                            return None
                elif attempt < _MAX_RETRIES - 1:
                    delay = _RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(f"Gemini TTS transient error, retrying in {delay}s: {err[:80]}")
                    time.sleep(delay)
                else:
                    logger.error(f"Gemini TTS failed: {err[:120]}")
                    return None
        return None

    def _synthesize_openai(self, text: str) -> bytes | None:
        """
        Calls the OpenAI TTS API. Returns complete WAV file bytes or None.
        Splits text at sentence boundaries if it exceeds the 4096-char limit.
        gpt-4o-mini-tts supports an `instructions` parameter for style/accent control.
        """
        if len(text) > self.openai_max_chunk_chars:
            sub_chunks = self._split_for_openai(text)
        else:
            sub_chunks = [text]

        # gpt-4o-mini-tts supports style instructions; older models ignore them
        supports_instructions = "gpt-4o" in self.openai_model

        wav_parts: list[bytes] = []
        for sub in sub_chunks:
            for attempt in range(2):
                try:
                    kwargs: dict = dict(
                        model=self.openai_model,
                        voice=self.openai_voice,
                        input=sub,
                        response_format="wav",
                    )
                    if supports_instructions:
                        kwargs["instructions"] = self.openai_instructions
                    response = self._openai_client.audio.speech.create(**kwargs)
                    wav_parts.append(response.read())
                    break
                except Exception as e:
                    err = str(e)
                    if attempt == 0 and _is_rate_limit(err):
                        logger.warning(f"OpenAI TTS rate limit, retrying in 5s: {err[:80]}")
                        time.sleep(5)
                    else:
                        logger.error(f"OpenAI TTS failed: {err[:120]}")
                        return None

        if len(wav_parts) == 1:
            return wav_parts[0]

        # Multiple sub-chunks: concatenate WAV files via ffmpeg
        tmp_files: list[str] = []
        out_path: str | None = None
        try:
            for part in wav_parts:
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.write(part)
                tmp.close()
                tmp_files.append(tmp.name)
            out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            out.close()
            out_path = out.name
            self._concat_wavs(tmp_files, out_path)
            with open(out_path, "rb") as f:
                return f.read()
        finally:
            for p in tmp_files:
                try: os.remove(p)
                except OSError: pass
            if out_path:
                try: os.remove(out_path)
                except OSError: pass

    def _split_for_openai(self, text: str) -> list[str]:
        """
        Splits text into sub-chunks under openai_max_chunk_chars.
        Splits at sentence boundaries.
        """
        limit = self.openai_max_chunk_chars
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            candidate = (current + " " + sentence).strip() if current else sentence
            if len(candidate) <= limit:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # If a single sentence is over limit, hard-split at word boundary
                if len(sentence) > limit:
                    words = sentence.split()
                    current = ""
                    for word in words:
                        trial = (current + " " + word).strip() if current else word
                        if len(trial) <= limit:
                            current = trial
                        else:
                            if current:
                                chunks.append(current)
                            current = word
                else:
                    current = sentence
        if current:
            chunks.append(current)
        return chunks or [text[:limit]]

    def _concat_wavs(self, wav_paths: list[str], output_path: str):
        """Concatenates multiple WAV files using soundfile + numpy.

        More robust than Python's wave module — handles non-standard headers
        that OpenAI TTS sometimes produces (e.g. placeholder nframes=0xFFFFFFFF).
        """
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

    def _write_chunk_wav(self, audio_data: bytes, output_path: str, is_raw_pcm: bool = True):
        """
        Writes audio data to a WAV file.
        If is_raw_pcm: wraps raw 24kHz 16-bit mono PCM bytes (Gemini output).
        If not: writes bytes directly as-is (OpenAI already returns a WAV file).
        """
        if is_raw_pcm:
            with wave.open(output_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)   # 16-bit = 2 bytes per sample
                wf.setframerate(24000)
                wf.writeframes(audio_data)
        else:
            with open(output_path, "wb") as f:
                f.write(audio_data)

    def _split_into_chunks(self, text: str) -> list[str]:
        """
        Groups paragraphs into semantic chunks for TTS:
        - intro   → first paragraph, own chunk
        - category header → short paragraph followed by another short one, own chunk
        - story   → short headline merged with its longer body (one chunk)
        - outro   → last paragraph, own chunk

        "Short" means ≤ 100 chars — distinguishes category names and headlines
        from body sentences. Stories are paired 2-per-chunk to halve API calls.
        All chunks are synthesized in parallel so fewer chunks = fewer quota hits.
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
                    # Both short → current is a category header, own chunk
                    chunks.append(para)
                    i += 1
                else:
                    # Short headline + long body → story; try to pair with the next story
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
