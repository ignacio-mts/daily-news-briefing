import os
import logging
import soundfile as sf
import numpy as np

# Suppress some common torch/kokoro warnings if needed
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger("news_briefing")

class AudioMaker:
    """
    Handles local Text-To-Speech generation using the Kokoro model.
    """
    def __init__(self, lang_code: str = 'e', voice: str = 'ef_dora'):
        """
        Initialize the Kokoro pipeline.
        
        lang_code: 'e' is used by Kokoro for Spanish (E is for Español).
                   Wait, Kokoro documentation states 'e' = ES, 'f' = FR, etc.
                   Let's ensure the pipeline is set up correctly for Spanish.
        voice: The specific voice pack. 'es_ar' implies Spanish Argentinian.
               Actually, in Kokoro v0.19+, Spanish voices are typically prefixed with 'e', e.g., 'em_alex' or 'ef_dora'.
               Wait, let's look up the exact voice code for Argentinian. 
               We will default to 'e' for the language and load 'es_ar' if it exists. 
               Assuming the user wants Spanish Argentinian, we will try `es_something` or dynamically pass it.
        """
        # We only import Kokoro here so it doesn't slow down the rest of the app if audio isn't used
        try:
            from kokoro import KPipeline
        except ImportError:
            logger.error("Kokoro TTS is not installed. Please run: uv add kokoro soundfile")
            raise

        logger.info(f"Initializing Kokoro TTS Pipeline (Language: {lang_code}). This may take a moment...")
        # Kokoro v0.19+ uses 'e' for Spanish.
        # 'a' = American English, 'b' = British, 'e' = Spanish, 'f' = French, 'h' = Hindi, etc.
        self.pipeline = KPipeline(lang_code=lang_code)
        self.default_voice = voice

    def generate_audio(self, text: str, output_path: str, voice: str = None, speed: float = 1.0) -> bool:
        """
        Generates audio for the given text and saves it to a WAV file.
        
        :param text: Text to synthesize.
        :param output_path: Path to save the resulting .wav file.
        :param voice: Voice tag to use (defaults to self.default_voice).
        :param speed: Speed multiplier (1.0 is normal).
        :return: True if successful, False otherwise.
        """
        v = voice or self.default_voice
        logger.info(f"Generating audio to {output_path} using voice '{v}' at speed {speed}x...")

        try:
            # The pipeline returns a generator. We will consume it to get all audio segments.
            generator = self.pipeline(
                text, voice=v, # voicepack
                speed=speed, split_pattern=r'\n+' # splits by paragraph
            )
            
            audio_pieces = []
            sample_rate = 24000 # Kokoro default sample rate
            
            for index, (gs, ps, audio) in enumerate(generator):
                if audio is not None:
                    audio_pieces.append(audio)
            
            if not audio_pieces:
                logger.warning(f"No audio generated for text: {text[:50]}...")
                return False

            # Concatenate all generated numpy arrays
            final_audio = np.concatenate(audio_pieces)
            
            # Save using soundfile
            sf.write(output_path, final_audio, sample_rate)
            logger.info(f"Audio successfully saved to {output_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to generate audio: {e}")
            return False

if __name__ == "__main__":
    # Simple test script
    logging.basicConfig(level=logging.INFO)
    print("Testing AudioMaker initialization and generation...")
    # NOTE: We need the correct Rioplatense voice name. 
    # Usually it's in the repo as something like 'em_jorge' or 'ef_dora' for ES, but let's test a basic English one first or standard ES if known.
    # From Kokoro docs, 'e' is Spanish. We will just use 'e' for now. We might need to fetch the exact voice model name online.
    try:
        maker = AudioMaker(lang_code='e', voice='ef_dora') # placeholder voice
        maker.generate_audio("Hola, esta es una prueba del generador de audio Kokoro. Espero que suene muy bien y realista.", "test_audio.wav")
        print("Done! Check test_audio.wav")
    except Exception as e:
        print(f"Error: {e}")
