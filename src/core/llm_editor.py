import os
import logging
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from src.core.provider_pool import build_provider_pool

logger = logging.getLogger("news_briefing")

class BriefingItem(BaseModel):
    title: str = Field(description="A clear, objective, non-clickbait headline for the story")
    summary: str = Field(description="A 2-paragraph summary of the story, synthesizing facts from all sources")
    sources: List[str] = Field(description="List of source names used (e.g., ['La Nacion', 'Clarín'])")
    urls: List[str] = Field(description="List of URLs corresponding to the sources")

class LLMEditor:
    def __init__(self, model_name: str = "gemini-flash-latest"):
        # Routes through OpenRouter chain: Qwen3 → DeepSeek → Gemini Flash →
        # GPT-4o-mini. Falls through only on rate-limit / 5xx errors.
        self._pool = build_provider_pool(temperature=0.2)

    def write_story(
        self,
        articles: List[Dict[str, Any]],
        language: str = "English",
        reader_profile: str = "",
    ) -> BriefingItem:
        """Writes a briefing item from a list of related articles."""
        if not articles:
            raise ValueError("No articles provided to write story")

        context_parts = []
        for i, art in enumerate(articles):
            source = art.get('source', 'Unknown')
            content = art.get('content_full') or art.get('summary') or "No content available"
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
            {reader_profile_block}"""),
            ("user", """Here are the source articles for this story:

            {context_text}

            Write the briefing item in {language}.
            """)
        ])

        reader_profile_block = ""
        if reader_profile and reader_profile.strip():
            reader_profile_block = (
                "5. **Reader profile**: Write for this specific reader — "
                "calibrate what to assume vs. explain accordingly:\n"
                f"            {reader_profile.strip()}"
            )

        invoke_input = {
            "context_text": context_text,
            "language": language,
            "reader_profile_block": reader_profile_block,
        }

        logger.info(f"Writing story from {len(articles)} sources...")
        result = self._pool.invoke(
            lambda p: (prompt | p.llm.with_structured_output(BriefingItem)).invoke(invoke_input),
            error_prefix="Write story: ",
        )

        unique_sources = {}
        for art in articles:
            if art.get('source') and art.get('url'):
                unique_sources[art['source']] = art['url']

        result.sources = list(unique_sources.keys())
        result.urls = list(unique_sources.values())

        return result
