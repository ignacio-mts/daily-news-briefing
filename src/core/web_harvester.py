import logging
import asyncio
import threading
from datetime import datetime, timedelta
from typing import List, Dict, Any
from urllib.parse import urljoin
import os
import json

# Limit concurrent Playwright/Chromium instances to avoid OOM on constrained runners
_playwright_semaphore = threading.Semaphore(2)

from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
import markdownify
import trafilatura

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# --- Playwright Interaction ---

async def fetch_page_markdown(url: str, timeout_ms: int = 15000) -> str:
    """Fetches a URL using Playwright, waits for network idle, and returns simplified Markdown."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()
        
        try:
            # Wait until there are no more than 2 network connections for at least 500 ms
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
        except Exception as e:
            logger.warning(f"Timeout or error waiting for networkidle on {url}. Proceeding with current DOM. {e}")
            
        html_content = await page.content()
        await browser.close()
        
    # Clean HTML before converting to markdown
    soup = BeautifulSoup(html_content, "html.parser")
    # Remove noise
    for tag in soup(["script", "style", "nav", "footer", "aside", "svg", "form", "iframe"]):
        tag.decompose()
        
    clean_html = str(soup)
    md_text = markdownify.markdownify(clean_html, heading_style="ATX", bypass_tables=True)
    return md_text

# --- LLM Link Extraction ---

class ArticleLink(BaseModel):
    title: str = Field(description="The title of the news article")
    url: str = Field(description="The absolute URL of the news article")

class ArticleList(BaseModel):
    articles: List[ArticleLink] = Field(description="A list of news articles extracted from the page")

def extract_news_links_with_llm(base_url: str, markdown_content: str) -> List[Dict[str, str]]:
    """Extract article links from homepage markdown using the configured LLM backend.

    Routes through the shared ProviderPool (Bedrock or OpenRouter, per
    LLM_BACKEND) so the web-scraping fallback uses the same models as the rest
    of the pipeline. Returns [] on any failure — the caller treats an empty
    result as "no links from this source" rather than a hard error.
    """
    from src.core.provider_pool import build_provider_pool

    try:
        pool = build_provider_pool()
    except Exception as e:
        logger.error(f"Could not build LLM pool for link extraction: {e}")
        return []

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert news curator. Your task is to extract links to news articles from a website's homepage markdown."),
        ("user", """
        Find all the links to news articles published recently (within the last 24 hours, or what appears to be the most recent news on the page).
        Ignore links to 'About Us', 'Contact', author profiles, category pages, tags, login pages, or advertisements. 
        Only return links that point to specific, individual news stories or articles.
        
        Website Base URL: {base_url}
        
        Extract the title and the URL for each article you find. Make sure URLs are absolute. If a URL is relative (starts with /), append it to the Base URL.
        
        Content:
        {markdown_content}
        """)
    ])

    invoke_input = {"base_url": base_url, "markdown_content": markdown_content[:60000]}

    try:
        response: ArticleList = pool.invoke(
            lambda p: (prompt | p.llm.with_structured_output(ArticleList)).invoke(invoke_input),
            error_prefix="Link extraction: ",
        )
        return [{"title": article.title, "url": article.url} for article in response.articles]
    except Exception as e:
        logger.error(f"Failed to extract links with LLM: {e}")
        return []

# --- Full Article Extraction ---

def extract_full_article(url: str) -> str:
    """Extracts the main content of an article using Trafilatura."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            return trafilatura.extract(downloaded) or ""
    except Exception as e:
        logger.warning(f"Trafilatura failed for {url}: {e}")
    return ""

# --- Main Harvester Entry Point ---

def harvest_web_source(source_name: str, web_url: str) -> List[Dict[str, Any]]:
    """Orchestrates the fallback web scraping process."""
    logger.info(f"Starting web harvest for {source_name} ({web_url})")

    with _playwright_semaphore:
        # 1. Fetch homepage markdown
        markdown_content = asyncio.run(fetch_page_markdown(web_url))
    
    if len(markdown_content) < 100:
        logger.warning(f"Could not retrieve meaningful content from {web_url}")
        return []
        
    # 2. Extract Links
    links = extract_news_links_with_llm(web_url, markdown_content)
    logger.info(f"Found {len(links)} potential article links via LLM on {web_url}")
    
    articles = []
    # 3. Process each link
    # Limit to max 20 articles per source to avoid API/Token exhaustion on fallback
    for item in links[:20]:
        article_url = item.get("url")
        title = item.get("title", "No Title")
        
        if not article_url:
            continue
            
        content_full = extract_full_article(article_url)
        
        if content_full and len(content_full) > 100:
            articles.append({
                "title": title,
                "url": article_url,
                "summary": content_full[:300] + "...", # Generate a quick summary from the content
                "published_date": datetime.now().isoformat(), # We assume recent since the LLM extracted it
                "author": "",
                "content_full": content_full
            })
            
    return articles
