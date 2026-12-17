"""
Smoke test for the TTS voice configured in config.yaml.

Synthesizes a short Rioplatense news sample using the real AudioMaker
pipeline (same model/voice/instruction as production) and writes an MP3.
Useful to audition a voice/model change end-to-end without running the
whole briefing.

Run locally or in CI (needs OPENROUTER_API_KEY and ffmpeg):
    uv run python scripts/tts_smoke_test.py
Output: tts_sample.mp3
"""
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.core.audio_maker import AudioMaker

SAMPLE_TEXT = (
    "Buenos días, este es el Estado de las cosas. "
    "El dólar volvió a subir y el Gobierno anunció un nuevo paquete de medidas económicas "
    "para contener la inflación. "
    "En el mundo, las potencias retomaron las negociaciones para destrabar el conflicto. "
    "Y en deportes, la selección argentina aseguró su clasificación. "
    "Este fue el Estado de las cosas, hasta la próxima edición."
)


def main() -> int:
    if not os.getenv("OPENROUTER_API_KEY"):
        print("ERROR: OPENROUTER_API_KEY no está seteada.")
        return 1

    root = os.path.join(os.path.dirname(__file__), "..")
    cfg_path = os.path.join(root, "config.yaml")
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(root, "config.example.yaml")
    tts_cfg = yaml.safe_load(open(cfg_path))["tts"]
    print(f"Modelo: {tts_cfg['model']} | Voz: {tts_cfg['voice']}")
    print(f"Estilo en prompt (Gemini): {'gemini' in tts_cfg['model'].lower()}")
    print(f"Sintetizando {len(SAMPLE_TEXT)} caracteres...")

    maker = AudioMaker(
        model=tts_cfg["model"],
        voice=tts_cfg["voice"],
        system_instruction=tts_cfg["system_instruction"],
    )
    out_path = os.path.join(os.getcwd(), "tts_sample.mp3")
    result = maker.generate_audio(SAMPLE_TEXT, out_path)

    if not result or not os.path.exists(out_path):
        print("ERROR: no se generó audio.")
        return 1
    size = os.path.getsize(out_path)
    print(f"OK: audio generado -> {out_path} ({size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
