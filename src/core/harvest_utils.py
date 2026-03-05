import os
import yaml
import json
import logging
import re
import feedparser
import dateparser
import trafilatura
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from src.core.web_harvester import harvest_web_source

# Setup logging
# Setup logging
# Note: BasicConfig should be handled by the entry point
logger = logging.getLogger(__name__)

def load_config() -> Dict[str, Any]:
    """Loads the main configuration file."""
    try:
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("config.yaml not found.")
        return {}

def sanitize_filename(name: str) -> str:
    """Sanitizes a string to be safe for filenames."""
    # Remove invalid characters, replace spaces with underscores, lower case
    s = re.sub(r'[\\/*?:"<>|]', "", name)
    s = s.replace(" ", "_")
    return s.lower()[:100]  # Limit length

def get_harvest_timestamp() -> str:
    """Gets the harvest timestamp from env or uses current time."""
    return os.getenv("HARVEST_TIMESTAMP", datetime.now().strftime("%Y%m%d-%H%M%S"))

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
    return delta <= timedelta(hours=48)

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
    
    HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }

    from curl_cffi import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def fetch_rss_source(source: Dict[str, str]) -> Dict[str, Any]:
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
            "needs_fallback": False,
            "web_url": source_web 
        }
        
        # Web only -> handle immediately as fallback queue
        if not source_rss and source_web:
            result["needs_fallback"] = True
            return result
            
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
            result["needs_fallback"] = True
            
        return result

    def fetch_web_source(result_obj: Dict[str, Any]) -> Dict[str, Any]:
        source_name = result_obj["source"]
        source_web = result_obj["web_url"]
        
        if not source_web:
            return result_obj
            
        try:
            logger.debug(f"Using WEB Fallback for {source_name} ({source_web})")
            articles = harvest_web_source(source_name, source_web)
            
            for article in articles:
                save_single_article(category, source_name, article)
                result_obj["count"] += 1
                
            if result_obj["count"] > 0:
                result_obj["error"] = None # Clear previous RSS error
        except Exception as e:
            result_obj["error"] = f"Web Fallback Failed: {e} (Previous error: {result_obj.get('error')})"
            logger.debug(f"Error processing web fallback for {source_name}: {e}")
            
        return result_obj

    results = []
    fallback_queue = []

    # Wave 1: Unthrottled RSS Harvesting
    with ThreadPoolExecutor() as executor:
        future_to_source = {executor.submit(fetch_rss_source, src): src for src in sources}
        for future in as_completed(future_to_source):
            try:
                res = future.result()
                if res["needs_fallback"]:
                    fallback_queue.append(res)
                else:
                    results.append(res)
                    if on_progress:
                        on_progress(res["source"], res["count"], res["error"])
            except Exception as exc:
                logger.error(f"RSS thread generated an exception: {exc}")

    # Wave 2: Throttled Web Fallback Harvesting (Max 2 workers)
    if fallback_queue:
        logger.debug(f"{len(fallback_queue)} sources require web fallback.")
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_fallback = {executor.submit(fetch_web_source, res_obj): res_obj for res_obj in fallback_queue}
            for future in as_completed(future_to_fallback):
                try:
                    res = future.result()
                    results.append(res)
                    if on_progress:
                        on_progress(res["source"], res["count"], res["error"])
                except Exception as exc:
                    logger.error(f"Web fallback thread generated an exception: {exc}")

    return results
