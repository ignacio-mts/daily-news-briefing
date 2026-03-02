import os
from src.core.harvest_utils import fetch_category_news
from dotenv import load_dotenv

def on_progress(source, count, error):
    status = "OK" if count > 0 else "FAIL"
    err_text = f" | Error: {error}" if error else ""
    print(f"[{status}] {source}: {count} articles saved.{err_text}")

def main():
    load_dotenv()
    print("Testing Dual Harvesting Strategy...")
    
    # We will test using an overriden source list
    test_sources = [
        # Pure RSS
        {"name": "BBC_Test_RSS", "rss": "http://feeds.bbci.co.uk/news/world/rss.xml"},
        # Pure Web
        {"name": "Meme_Test_WEB", "web": "https://www.techmeme.com"},
        # Mixed (Should use RSS)
        {"name": "Mixed_Test", "rss": "http://rss.slashdot.org/Slashdot/slashdotMain", "web": "https://slashdot.org"}
    ]
    
    # Force a harvest to the 'test_category'
    results = fetch_category_news("test_category", sources_override=test_sources, on_progress=on_progress)
    
    print("\nFinal Results:")
    for r in results:
        print(r)

if __name__ == "__main__":
    main()
