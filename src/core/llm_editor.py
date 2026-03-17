import os
import logging
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

logger = logging.getLogger("news_briefing")

class BriefingItem(BaseModel):
    title: str = Field(description="A clear, objective, non-clickbait headline for the story")
    summary: str = Field(description="A 2-paragraph summary of the story, synthesizing facts from all sources")
    sources: List[str] = Field(description="List of source names used (e.g., ['La Nacion', 'Clarín'])")
    urls: List[str] = Field(description="List of URLs corresponding to the sources")

class LLMEditor:
    def __init__(self, model_name: str = "gemini-flash-latest"):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")
        
        # Use Pro model for better writing quality
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.2 
        )

    import time
    import random

    def _retry_with_backoff(self, func, **kwargs):
        max_retries = 5
        base_delay = 10
        
        for attempt in range(max_retries):
            try:
                return func(**kwargs)
            except Exception as e:
                error_str = str(e).lower()
                retryable_errors = ["429", "503", "500", "502", "resource_exhausted", "too_many_requests", "service unavailable", "internal server error"]
                
                if any(err in error_str for err in retryable_errors):
                    delay = (base_delay * (2 ** attempt)) + self.random.uniform(1, 5) if hasattr(self, 'random') else (base_delay * (2 ** attempt)) + __import__('random').uniform(1, 5)
                    logger.warning(f"API busy or error ({str(e)[:50]}). Retrying in {delay:.2f}s... (Attempt {attempt+1}/{max_retries})")
                    __import__('time').sleep(delay)
                else:
                    raise e
        raise Exception("Max retries exceeded for API errors.")

    def write_story(self, articles: List[Dict[str, Any]], language: str = "English") -> BriefingItem:
        """Writes a briefing item from a list of related articles."""
        if not articles:
            raise ValueError("No articles provided to write story")

        # Prepare content context
        # Use 'content_full' if available, else 'summary'
        context_parts = []
        for i, art in enumerate(articles):
            source = art.get('source', 'Unknown')
            content = art.get('content_full') or art.get('summary') or "No content available"
            # Limit content length to avoid massive context if articles are huge
            # 10k chars per article is generous enough for Gemini 1.5
            cleaned_content = content[:15000] 
            context_parts.append(f"--- Article {i+1} from {source} ---\nLink: {art.get('url')}\nContent:\n{cleaned_content}\n")
            
        context_text = "\n".join(context_parts)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert News Editor for a premium daily briefing.
            Your goal is to write a concise, objective, and high-quality summary of a news story based on multiple sources.
            The language of the briefing MUST be **{language}**.
            
            Guidelines:
            1. **Title**: Professional, descriptive, non-clickbait. Clear and matter-of-fact. In {language}.
            2. **Summary**: Detailed and comprehensive summary. Do not limit yourself to 2 paragraphs if more are needed to explain the context. Synthesize facts. Avoid "According to...", just state the facts unless attribution is critical for an opinion. Write in {language}.
            3. **Tone**: Objective, serious, informative. No "Ragebait" or emotional manipulation. Use a engaging but formal news tone.
            4. **Sources**: List the names of the sources you used.
            """),
            ("user", """Here are the source articles for this story:
            
            {context_text}
            
            Write the briefing item in {language}.
            """)
        ])

        structured_llm = self.llm.with_structured_output(BriefingItem)
        chain = prompt | structured_llm
        
        try:
            logger.info(f"Writing story from {len(articles)} sources...")
            result = self._retry_with_backoff(
                chain.invoke,
                input={
                    "context_text": context_text,
                    "language": language
                }
            )
            
            # Ensure URLs match the sources (rudimentary check, or just pass them through)
            # The LLM might hallucinate URLs or mix them up. 
            # Better approach: We pass the URLs to the function, and just ask LLM for text.
            # But let's see if the LLM can map them correctly. 
            # Actually, to be safe, let's override the URLs in the result with the actual URLs from the input articles.
            
            unique_sources = {}
            for art in articles:
                if art.get('source') and art.get('url'):
                    unique_sources[art['source']] = art['url']
            
            result.sources = list(unique_sources.keys())
            result.urls = list(unique_sources.values())
            
            return result
        except Exception as e:
            logger.error(f"Writing failed: {e}")
            # Fallback
            return BriefingItem(
                title="Error generating story", 
                summary=f"Could not generate summary due to error: {e}",
                sources=[],
                urls=[]
            )
