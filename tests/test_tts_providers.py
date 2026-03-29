"""
Diagnostic script to verify TTS providers are responding.
Run with: uv run python tests/test_tts_providers.py
"""
import os
import sys
import tempfile

from dotenv import load_dotenv

load_dotenv()

TEST_TEXT = "Buenos días. Este es un test del sistema de audio del resumen de noticias."
_PASS = "\033[92m✓\033[0m"
_FAIL = "\033[91m✗\033[0m"


def test_gemini_tts() -> bool:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print(f"  {_FAIL} GOOGLE_API_KEY not set")
        return False
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-pro-preview-tts",
            contents=TEST_TEXT,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Aoede")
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
            print(f"  {_FAIL} Empty audio response")
            return False
        print(f"  {_PASS} Gemini TTS responded — {len(data):,} bytes of audio")
        return True
    except Exception as e:
        err = str(e)
        if "RESOURCE_EXHAUSTED" in err or "429" in err:
            if "spending cap" in err.lower():
                print(f"  {_FAIL} Project spending cap exceeded")
            elif "daily" in err.lower() or "per_day" in err.lower() or "GenerateRequestsPerDay" in err:
                print(f"  {_FAIL} Daily quota exhausted (50 req/day reached)")
            else:
                print(f"  {_FAIL} Rate limited (RPM): {err[:120]}")
        elif "API_KEY" in err or "PERMISSION_DENIED" in err:
            print(f"  {_FAIL} Auth error: {err[:120]}")
        else:
            print(f"  {_FAIL} Error: {err[:120]}")
        return False


def test_openai_tts() -> bool:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(f"  {_FAIL} OPENAI_API_KEY not set")
        return False
    try:
        import openai

        client = openai.OpenAI(api_key=api_key)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        response = client.audio.speech.create(
            model="tts-1-hd",
            voice="nova",
            input=TEST_TEXT,
            response_format="wav",
        )
        audio_bytes = response.read()
        print(f"  {_PASS} OpenAI TTS responded — {len(audio_bytes):,} bytes of audio")
        os.unlink(tmp_path)
        return True
    except Exception as e:
        err = str(e)
        if "429" in err or "rate" in err.lower():
            print(f"  {_FAIL} Rate limited: {err[:120]}")
        elif "401" in err or "auth" in err.lower() or "key" in err.lower():
            print(f"  {_FAIL} Auth error: {err[:120]}")
        else:
            print(f"  {_FAIL} Error: {err[:120]}")
        return False


if __name__ == "__main__":
    print("─" * 50)
    print("TTS Provider Diagnostics")
    print("─" * 50)

    print("\nGemini TTS (gemini-2.5-pro-preview-tts, voice=Aoede):")
    gemini_ok = test_gemini_tts()

    print("\nOpenAI TTS (tts-1-hd, voice=nova):")
    openai_ok = test_openai_tts()

    print("\n─" * 50)
    print("Summary:")
    if gemini_ok and openai_ok:
        print("  Both providers available — pipeline will use Gemini (primary).")
    elif openai_ok:
        print("  Gemini unavailable — pipeline will fall back to OpenAI TTS.")
    elif gemini_ok:
        print("  OpenAI unavailable — pipeline will use Gemini only (no fallback).")
    else:
        print("  Both providers unavailable — audio generation will fail.")

    print()
    sys.exit(0 if (gemini_ok or openai_ok) else 1)
