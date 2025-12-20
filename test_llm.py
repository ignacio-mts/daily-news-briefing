import os
import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test_llm")

def test_model(model_name):
    logger.info(f"Testing model: {model_name}")
    try:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0
        )
        response = llm.invoke("Hello, are you working?")
        logger.info(f"✅ {model_name} Success: {response.content}")
        return True
    except Exception as e:
        logger.error(f"❌ {model_name} Failed: {e}")
        return False

if __name__ == "__main__":
    models_to_test = [
        "gemini-1.5-flash",
        "models/gemini-1.5-flash",
        "gemini-1.5-flash-latest",
        "gemini-1.5-flash-001",
        "gemini-1.5-flash-002",
        "gemini-2.0-flash-exp",
    ]
    
    for m in models_to_test:
        test_model(m)
