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

    results = []

    for source in sources:
        source_name = source["name"]
        source_url = source["url"]
        

            
        source_saved_count = 0
        article_errors = []
        error_msg = None
        
        try:
            # Fetch feed content first...
            import requests
            try:
                response = requests.get(source_url, headers=HEADERS, timeout=15)
                response.raise_for_status()
                feed_content = response.content
            except Exception as e:
                error_msg = str(e)
                logger.debug(f"Failed to fetch feed {source_name} ({source_url}): {e}") 
                results.append({"source": source_name, "count": 0, "error": error_msg, "article_errors": []})
                if on_progress:
                     on_progress(source_name, 0, error_msg)
                continue

            feed = feedparser.parse(feed_content)
            
            if feed.bozo:
                logger.warning(f"Issues parsing feed {source_name}: {feed.bozo_exception}")

            for entry in feed.entries:
                # Parse date
                published_str = entry.get("published", entry.get("updated", ""))
                published_dt = dateparser.parse(published_str) if published_str else None
                
                if is_recent(published_dt):
                    link = entry.get("link", "")
                    content_full = ""
                    
                    if link:
                        try:
                            response = requests.get(link, headers=HEADERS, timeout=20) 
                            if response.status_code == 200:
                                downloaded = response.text
                            else:
                                downloaded = None

                            if downloaded:
                                content_full = trafilatura.extract(downloaded) or ""
                        except Exception as e:
                            logger.debug(f"Failed to fetch content for {link}: {e}") 
                            article_errors.append(f"{link}: {str(e)}")
                    
                    article = {
                        "title": entry.get("title", "No Title"),
                        "url": link,
                        "summary": entry.get("summary", ""),
                        "published_date": published_dt.isoformat() if published_dt else None,
                        "author": entry.get("author", ""),
                        "content_full": content_full
                    }
                    
                    save_single_article(category, source_name, article)
                    source_saved_count += 1
                
        except Exception as e:
            error_msg = str(e)
            logger.debug(f"Error processing {source_name}: {e}")
        
        results.append({
            "source": source_name, 
            "count": source_saved_count, 
            "error": error_msg,
            "article_errors": article_errors
        })
        
        if on_progress:
            on_progress(source_name, source_saved_count, error_msg)

    return results
