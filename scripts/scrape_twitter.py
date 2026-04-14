"""
Twitter Scraper using tweety-ns (Python 3.13 Compatible)
Scrapes disaster-related tweets without API

This script:
- Uses tweety-ns (works with Python 3.13)
- No API key needed
- Scrapes tweets by keyword
- Saves to JSON format
"""

import json
import yaml
from pathlib import Path
from datetime import datetime, timedelta
import logging
from typing import List, Dict
from tqdm import tqdm
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from tweety import Twitter
    TWEETY_AVAILABLE = True
except ImportError:
    TWEETY_AVAILABLE = False
    logger.warning("tweety-ns not installed. Run: pip install tweety-ns")


class TwitterScraperTweety:
    """Scrapes Twitter using tweety-ns (Python 3.13 compatible)"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the scraper"""
        # Check if tweety is available
        if not TWEETY_AVAILABLE:
            raise ImportError(
                "tweety-ns is required but not installed.\n"
                "Install it with: pip install tweety-ns"
            )
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup paths
        self.raw_data_dir = Path(self.config['PATHS']['RAW_DATA'])
        self.output_dir = self.raw_data_dir / 'twitter_scraped'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get disaster keywords
        self.disaster_keywords = self.config.get('DISASTER_KEYWORDS', {})
        
        # Initialize Twitter client
        self.app = Twitter("session")
        
        logger.info("Twitter Scraper (tweety-ns) initialized")
    
    def build_search_query(self, disaster_type: str) -> str:
        """Build search query for disaster type"""
        keywords = self.disaster_keywords.get(disaster_type, [disaster_type])
        # Use first few keywords
        return ' OR '.join(keywords[:3])
    
    def scrape_tweets(
        self,
        query: str,
        max_tweets: int = 100
    ) -> List[Dict]:
        """
        Scrape tweets matching query
        
        Args:
            query: Search query
            max_tweets: Maximum tweets to scrape
            
        Returns:
            List of tweet dictionaries
        """
        tweets = []
        
        logger.info(f"Scraping tweets for: {query}")
        logger.info(f"Target: {max_tweets} tweets")
        
        try:
            # Search tweets
            all_tweets = self.app.search(query, wait_time=2)
            
            # Collect tweets with progress bar
            with tqdm(total=max_tweets, desc="Scraping") as pbar:
                for tweet in all_tweets:
                    if len(tweets) >= max_tweets:
                        break
                    
                    # Extract tweet data
                    tweet_data = {
                        'id': str(tweet.id),
                        'text': tweet.text,
                        'date': tweet.created_on,
                        'user': tweet.author.username if tweet.author else 'unknown',
                        'likes': tweet.likes if hasattr(tweet, 'likes') else 0,
                        'retweets': tweet.retweet_counts if hasattr(tweet, 'retweet_counts') else 0,
                        'replies': tweet.reply_counts if hasattr(tweet, 'reply_counts') else 0,
                        'url': f"https://twitter.com/i/web/status/{tweet.id}",
                        'language': tweet.language if hasattr(tweet, 'language') else 'en',
                        'has_media': bool(tweet.media) if hasattr(tweet, 'media') else False,
                    }
                    
                    tweets.append(tweet_data)
                    pbar.update(1)
                    
                    # Small delay
                    time.sleep(0.5)
            
            logger.info(f"Successfully scraped {len(tweets)} tweets")
            
        except Exception as e:
            logger.error(f"Error scraping tweets: {e}")
        
        return tweets
    
    def scrape_disaster_type(
        self,
        disaster_type: str,
        max_tweets: int = 100
    ) -> List[Dict]:
        """Scrape tweets for a disaster type"""
        query = self.build_search_query(disaster_type)
        tweets = self.scrape_tweets(query, max_tweets)
        
        # Add disaster type label
        for tweet in tweets:
            tweet['disaster_type'] = disaster_type
            tweet['source'] = 'twitter_scraped'
        
        return tweets
    
    def scrape_all_disasters(
        self,
        max_per_disaster: int = 50  # Reduced for testing
    ) -> Dict[str, List[Dict]]:
        """Scrape tweets for all disaster types"""
        all_data = {}
        
        disaster_classes = [
            d for d in self.config['DISASTER_CLASSES']
            if d != 'not_disaster'
        ]
        
        logger.info(f"Scraping {len(disaster_classes)} disaster types")
        
        for disaster_type in disaster_classes:
            logger.info(f"\n{'='*70}")
            logger.info(f"Scraping: {disaster_type.upper()}")
            logger.info('='*70)
            
            tweets = self.scrape_disaster_type(
                disaster_type=disaster_type,
                max_tweets=max_per_disaster
            )
            
            all_data[disaster_type] = tweets
            
            # Save intermediate results
            self.save_tweets(tweets, disaster_type)
            
            # Delay between disaster types
            time.sleep(3)
        
        return all_data
    
    def save_tweets(self, tweets: List[Dict], disaster_type: str):
        """Save tweets to JSON file"""
        if not tweets:
            logger.warning(f"No tweets to save for {disaster_type}")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"{disaster_type}_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(tweets, f, indent=2, ensure_ascii=False)
        
        logger.info(f"[SUCCESS] Saved {len(tweets)} tweets to {filename}")


def main():
    """Main function"""
    print("="*70)
    print("TWITTER SCRAPER (tweety-ns - Python 3.13 Compatible)")
    print("="*70)
    print("\nThis script uses tweety-ns to scrape Twitter.")
    print("No API key needed!\n")
    
    # Check if tweety is installed
    if not TWEETY_AVAILABLE:
        print("[ERROR] tweety-ns is not installed")
        print("\nPlease install it first:")
        print("  pip install tweety-ns")
        print("\nThen run this script again.")
        return
    
    print("[INFO] tweety-ns is installed")
    print("[INFO] Starting scraper...\n")
    
    # Initialize scraper
    try:
        scraper = TwitterScraperTweety()
    except Exception as e:
        print(f"[ERROR] Failed to initialize: {e}")
        return
    
    # Scrape
    print("="*70)
    print("SCRAPING CONFIGURATION")
    print("="*70)
    print("Tweets per disaster: 50 (reduced for testing)")
    print("Language: English")
    print("="*70)
    print("\nStarting scraping...\n")
    
    try:
        all_data = scraper.scrape_all_disasters(max_per_disaster=50)
        
        # Print statistics
        total = sum(len(tweets) for tweets in all_data.values())
        
        print("\n" + "="*70)
        print("SCRAPING COMPLETE!")
        print("="*70)
        print(f"Total tweets collected: {total}")
        print(f"\nBreakdown:")
        for disaster_type, tweets in all_data.items():
            print(f"  {disaster_type}: {len(tweets)}")
        print(f"\nData saved to: {scraper.output_dir}")
        print("="*70)
        
    except Exception as e:
        print(f"\n[ERROR] Scraping failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()