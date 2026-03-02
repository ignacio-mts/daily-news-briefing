import logging
import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Any
from urllib.parse import urljoin
import os
import json

from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
import markdownify
import trafilatura

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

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

def extract_news_links_with_llm(base_url: str, markdown_content: str) -> List[Dict[str, str]]:
    """Uses Gemini Flash to extract article links from the markdown."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.error("GOOGLE_API_KEY not set")
        return []
        
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.0
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert news curator. Your task is to extract links to news articles from a website's homepage markdown."),
        ("user", """
        Find all the links to news articles published recently (within the last 48 hours, or what appears to be the most recent news on the page).
        Ignore links to 'About Us', 'Contact', author profiles, category pages, tags, login pages, or advertisements. 
        Only return links that point to specific, individual news stories or articles.
        
        Website Base URL: {base_url}
        
        Extract the title and the URL for each article you find. Make sure URLs are absolute. If a URL is relative (starts with /), append it to the Base URL.
        
        Return the result as a raw JSON array of objects, where each object has "title" and "url" keys. No markdown formatting block around the JSON.
        
        Example output format:
        [
            {{"title": "SpaceX launches new rocket", "url": "https://example.com/spacex-launch"}},
            {{"title": "Election results announced", "url": "https://example.com/politics/election"}}
        ]
        
        Content:
        {markdown_content}
        """)
    ])
    
    try:
        response = llm.invoke(prompt.format_prompt(base_url=base_url, markdown_content=markdown_content[:60000]))
        
        # Clean up potential markdown blocks from LLM output
        text = response.content.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
            
        links = json.loads(text.strip())
        return links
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
    
    # 1. Fetch homepage markdown
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
    markdown_content = loop.run_until_complete(fetch_page_markdown(web_url))
    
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
