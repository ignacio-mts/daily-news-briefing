import os
import re
import subprocess
import tempfile
import time
import wave
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger("news_briefing")

# One paragraph per chunk — prevents the TTS engine from accelerating at the
# end of large blocks. Chunks are synthesized in parallel and concatenated.
_MAX_RETRIES = 4
_RETRY_BASE_DELAY = 6  # seconds
_MAX_WORKERS = 2  # gemini-2.5-flash-tts quota is 10 RPM; keep well below to avoid 429s


class AudioMaker:
    """
    Handles Text-To-Speech generation using the Gemini TTS API.
    Outputs a 24kHz mono 16-bit WAV file.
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
    ):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        try:
            from google import genai
            self._client = genai.Client(api_key=api_key)
        except ImportError:
            logger.error("google-genai is not installed. Run: uv add google-genai")
            raise

        self.model = model
        self.voice = voice
        self.system_instruction = system_instruction

    def generate_audio(self, text: str, output_path: str) -> str | None:
        """
        Synthesizes audio chunks in parallel, merges with crossfade,
        speeds up via ffmpeg atempo, converts to MP3.
        output_path should end in .wav.
        """
        chunks = self._split_into_chunks(text)
        logger.info(
            f"Generating audio in {len(chunks)} chunk(s) in parallel "
            f"(voice={self.voice}, model={self.model}) → {output_path}"
        )

        # Synthesize all chunks in parallel, preserve order
        results: dict[int, bytes] = {}
        with ThreadPoolExecutor(max_workers=min(len(chunks), _MAX_WORKERS)) as pool:
            futures = {pool.submit(self._synthesize, chunk): i for i, chunk in enumerate(chunks)}
            for future in as_completed(futures):
                i = futures[future]
                pcm = future.result()
                if pcm is None:
                    logger.error(f"Chunk {i + 1} failed, aborting.")
                    return None
                logger.info(f"  Chunk {i + 1}/{len(chunks)} done.")
                results[i] = pcm

        tmp_wavs: list[str] = []
        try:
            for i in range(len(chunks)):
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.close()
                self._save_wav(results[i], tmp.name)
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
        except Exception as e:
            logger.error(f"MP3 conversion failed (keeping WAV): {e}")
            return output_path

    def _concat_wavs(self, wav_paths: list[str], output_path: str):
        """Concatenates multiple WAV files using ffmpeg concat filter."""
        inputs = []
        for p in wav_paths:
            inputs += ["-i", p]

        n = len(wav_paths)
        filter_inputs = "".join(f"[{i}]" for i in range(n))
        filter_complex = f"{filter_inputs}concat=n={n}:v=0:a=1[out]"

        cmd = (
            ["ffmpeg", "-y"]
            + inputs
            + ["-filter_complex", filter_complex, "-map", "[out]", output_path]
        )
        subprocess.run(cmd, check=True, capture_output=True)

    def _synthesize(self, text: str) -> bytes | None:
        """Calls the Gemini TTS API for a single text chunk and returns raw PCM bytes.
        Retries on transient errors (500, 429) with exponential backoff.
        """
        from google.genai import types

        # Gemini TTS doesn't support system_instruction in GenerateContentConfig;
        # prepend the style prompt directly to the text contents instead.
        styled_text = f"{self.system_instruction}\n\n{text}"

        for attempt in range(_MAX_RETRIES):
            try:
                response = self._client.models.generate_content(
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
                    raise RuntimeError("Empty audio response from TTS API")
                return data
            except Exception as e:
                err = str(e)
                non_retryable = any(code in err for code in ("INVALID_ARGUMENT", "API_KEY", "PERMISSION_DENIED"))
                if not non_retryable and attempt < _MAX_RETRIES - 1:
                    delay = _RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(f"TTS chunk failed ({err[:80]}), retrying in {delay}s (attempt {attempt+1}/{_MAX_RETRIES})")
                    time.sleep(delay)
                else:
                    logger.error(f"TTS synthesis failed for chunk: {e}")
                    return None
        return None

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

    def _save_wav(self, pcm_data: bytes, output_path: str):
        """Wraps raw 24kHz 16-bit mono PCM bytes into a WAV file."""
        with wave.open(output_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)   # 16-bit = 2 bytes per sample
            wf.setframerate(24000)
            wf.writeframes(pcm_data)
