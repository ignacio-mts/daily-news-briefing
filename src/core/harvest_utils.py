import os
import yaml

from src.core.config_file import load_config_file
import json
import logging
import re
import feedparser
import dateparser
import trafilatura
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, List, Any, Optional
from src.core.web_harvester import harvest_web_source

# Setup logging
# Setup logging
# Note: BasicConfig should be handled by the entry point
logger = logging.getLogger(__name__)

def load_config() -> Dict[str, Any]:
    """Loads the main configuration file."""
    try:
        return load_config_file()
    except FileNotFoundError:
        logger.error("Config not found (config.yaml / config.example.yaml).")
        return {}

def sanitize_filename(name: str) -> str:
    """Sanitizes a string to be safe for filenames."""
    # Remove invalid characters, replace spaces with underscores, lower case
    s = re.sub(r'[\\/*?:"<>|]', "", name)
    s = s.replace(" ", "_")
    return s.lower()[:100]  # Limit length

def get_harvest_timestamp() -> str:
    """Gets the harvest timestamp from env or uses current time."""
    return os.getenv("HARVEST_TIMESTAMP", datetime.now(ZoneInfo("America/Buenos_Aires")).strftime("%Y%m%d-%H%M%S"))

def save_single_article(category: str, source_name: str, article: Dict[str, Any]):
    """Saves a single article to a JSON file."""
    timestamp_dir = get_harvest_timestamp()
    workspace_dir = os.path.join("workspace/raw_news", timestamp_dir)
    
    # Sanitize inputs
    safe_category = sanitize_filename(category)
    safe_source = sanitize_filename(source_name)
    safe_title = sanitize_filename(article.get("title", "untitled"))
    
    # Create directory: workspace/raw_news/{timestamp}/{category}/{site}/
    target_dir = os.path.join(workspace_dir, safe_category, safe_source)
    os.makedirs(target_dir, exist_ok=True)
    
    filename = f"{safe_title}.json"
    filepath = os.path.join(target_dir, filename)
    
    data = {
        "category": category,
        "source": source_name,
        "fetched_at": datetime.now().isoformat(),
        **article
    }
    
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Failed to save article {filepath}: {e}")

def is_recent(entry_date: Optional[datetime]) -> bool:
    """Checks if the article was published in the last 24 hours."""
    if not entry_date:
        return True # Default to keep if no date (conservative)
    
    # Ensure timezone awareness compatibility
    now = datetime.now(entry_date.tzinfo)
    delta = now - entry_date
    return delta <= timedelta(hours=24)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

def fetch_source(category: str, source: Dict[str, str]) -> Dict[str, Any]:
    """
    Fetches news for a single source, handling RSS and Web Fallback.
    """
    from curl_cffi import requests
    
    source_name = source["name"]
    source_rss = source.get("rss")
    source_web = source.get("web")
    if not source_rss and "url" in source:
        source_rss = source["url"]
        
    result = {
        "source": source_name,
        "count": 0,
        "error": None,
        "article_errors": [],
        "web_url": source_web,
        "category": category
    }
    
    # helper for web fallback
    def _do_web_fallback(res_obj):
        if not source_web:
            return res_obj
        try:
            logger.debug(f"Using WEB Fallback for {source_name} ({source_web})")
            articles = harvest_web_source(source_name, source_web)
            
            for article in articles:
                save_single_article(category, source_name, article)
                res_obj["count"] += 1
                
            if res_obj["count"] > 0:
                res_obj["error"] = None # Clear previous error
        except Exception as e:
            res_obj["error"] = f"Web Fallback Failed: {e} (Previous error: {res_obj.get('error')})"
            logger.debug(f"Error processing web fallback for {source_name}: {e}")
        return res_obj
    
    # Web only -> handle immediately as fallback queue
    if not source_rss and source_web:
        return _do_web_fallback(result)
        
    # No feed configured at all
    if not source_rss and not source_web:
        result["error"] = "No valid 'rss' or 'web' endpoints configured for this source."
        return result
        
    try:
        logger.debug(f"Attempting RSS fetch for {source_name} ({source_rss})")
        response = requests.get(source_rss, headers=HEADERS, timeout=15, impersonate="chrome")
        response.raise_for_status()
        feed_content = response.content
        
        feed = feedparser.parse(feed_content)
        if feed.bozo:
            logger.warning(f"Issues parsing feed {source_name}: {feed.bozo_exception}")

        for entry in feed.entries:
            published_str = entry.get("published", entry.get("updated", ""))
            published_dt = dateparser.parse(published_str) if published_str else None
            
            if is_recent(published_dt):
                link = entry.get("link", "")
                content_full = ""
                
                if link:
                    try:
                        response = requests.get(link, headers=HEADERS, timeout=20, impersonate="chrome") 
                        if response.status_code == 200:
                            downloaded = response.text
                            content_full = trafilatura.extract(downloaded) or ""
                    except Exception as e:
                        logger.debug(f"Failed to fetch content for {link}: {e}") 
                        result["article_errors"].append(f"{link}: {str(e)}")
                
                article = {
                    "title": entry.get("title", "No Title"),
                    "url": link,
                    "summary": entry.get("summary", ""),
                    "published_date": published_dt.isoformat() if published_dt else None,
                    "author": entry.get("author", ""),
                    "content_full": content_full
                }
                
                save_single_article(category, source_name, article)
                result["count"] += 1
                
    except Exception as e:
        result["error"] = f"RSS Failed: {e}"
        logger.debug(f"Failed to fetch RSS for {source_name}: {e}")
        
    if result["count"] == 0 and source_web:
        return _do_web_fallback(result)
        
    return result

def fetch_category_news(category: str, sources_override: Optional[List[Dict[str, str]]] = None, on_progress: Optional[callable] = None) -> List[Dict[str, Any]]:
    """
    Fetches news for a specific category from configured RSS sources.
    Saves the results directly to the filesystem.
    Returns a list of results per source: {'source': name, 'count': saved_count, 'error': str|None}
    """
    config = load_config()
    
    if sources_override is not None:
        sources = sources_override
    else:
        # Try new structure first
        sources = config.get("categories", {}).get(category, {}).get("feeds", [])
        
        # Fallback to old structure
        if not sources:
            sources = config.get("rss_sources", {}).get(category, [])
    
    if not sources:
        logger.warning(f"No RSS sources found for category '{category}'.")
        return []
    
    logger.debug(f"Fetching RSS news for category: {category} from {len(sources)} sources")
    
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = []

    with ThreadPoolExecutor(max_workers=50) as executor:
        future_to_source = {executor.submit(fetch_source, category, src): src for src in sources}
        for future in as_completed(future_to_source):
            try:
                res = future.result()
                results.append(res)
                if on_progress:
                    on_progress(res["source"], res["count"], res["error"])
            except Exception as exc:
                logger.error(f"Thread generated an exception: {exc}")

    return results
