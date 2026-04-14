"""
Twitter Data Collection Script for Disaster Classification
Uses Twitter API v2 for streaming and searching disaster-related posts
"""

import tweepy
import json
import yaml
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional
import logging
from tqdm import tqdm
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TwitterDataCollector:
    """Collects disaster-related tweets using Twitter API v2"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the Twitter data collector"""
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup API authentication
        self.setup_api()
        
        # Create output directory
        self.output_dir = Path(self.config['PATHS']['RAW_DATA']) / 'twitter'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Twitter Data Collector initialized")
    
    def setup_api(self):
        """Setup Twitter API v2 client"""
        try:
            # Get API credentials from config
            bearer_token = self.config['API_KEYS']['TWITTER_BEARER_TOKEN']
            
            # Initialize API v2 client
            self.client = tweepy.Client(
                bearer_token=bearer_token,
                wait_on_rate_limit=True
            )
            
            logger.info("Twitter API v2 client initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Twitter API: {e}")
            raise
    
    def build_search_query(self, disaster_type: str) -> str:
        """
        Build search query for a specific disaster type
        
        Args:
            disaster_type: Type of disaster (e.g., 'earthquake', 'flood')
            
        Returns:
            Query string for Twitter API
        """
        keywords = self.config['DISASTER_KEYWORDS'].get(disaster_type, [])
        
        # Build OR query from keywords
        keyword_query = ' OR '.join([f'"{kw}"' for kw in keywords[:5]])  # Limit to 5 keywords
        
        # Add filters to improve data quality
        # -is:retweet: exclude retweets
        # has:images: only tweets with images
        # lang:en: English tweets (can be modified for multilingual)
        query = f"({keyword_query}) -is:retweet has:images lang:en"
        
        return query
    
    def search_recent_tweets(
        self, 
        disaster_type: str, 
        max_results: int = 100,
        days_back: int = 7
    ) -> List[Dict]:
        """
        Search recent tweets for a specific disaster type
        
        Args:
            disaster_type: Type of disaster to search for
            max_results: Maximum number of tweets to retrieve per request
            days_back: How many days back to search
            
        Returns:
            List of tweet dictionaries
        """
        query = self.build_search_query(disaster_type)
        logger.info(f"Searching tweets for disaster type: {disaster_type}")
        logger.info(f"Query: {query}")
        
        # Calculate start time
        start_time = datetime.utcnow() - timedelta(days=days_back)
        
        all_tweets = []
        
        try:
            # Search tweets
            tweets = self.client.search_recent_tweets(
                query=query,
                max_results=max_results,
                start_time=start_time,
                tweet_fields=['created_at', 'text', 'author_id', 'geo', 
                             'entities', 'public_metrics', 'lang'],
                expansions=['attachments.media_keys', 'author_id', 'geo.place_id'],
                media_fields=['url', 'preview_image_url', 'type', 'width', 'height'],
                place_fields=['full_name', 'country', 'geo']
            )
            
            if not tweets.data:
                logger.warning(f"No tweets found for {disaster_type}")
                return []
            
            # Process tweets
            for tweet in tweets.data:
                tweet_data = {
                    'id': tweet.id,
                    'text': tweet.text,
                    'created_at': tweet.created_at.isoformat() if tweet.created_at else None,
                    'author_id': tweet.author_id,
                    'disaster_type': disaster_type,
                    'language': tweet.lang,
                    'metrics': tweet.public_metrics if hasattr(tweet, 'public_metrics') else {},
                    'collected_at': datetime.utcnow().isoformat()
                }
                
                # Add media information if available
                if tweets.includes and 'media' in tweets.includes:
                    media_list = []
                    for media in tweets.includes['media']:
                        if media.type in ['photo', 'video']:
                            media_list.append({
                                'type': media.type,
                                'url': media.url if hasattr(media, 'url') else None,
                                'preview_url': media.preview_image_url if hasattr(media, 'preview_image_url') else None
                            })
                    tweet_data['media'] = media_list
                
                # Add location if available
                if hasattr(tweet, 'geo') and tweet.geo:
                    tweet_data['geo'] = {
                        'place_id': tweet.geo.get('place_id'),
                        'coordinates': tweet.geo.get('coordinates')
                    }
                
                all_tweets.append(tweet_data)
            
            logger.info(f"Collected {len(all_tweets)} tweets for {disaster_type}")
            
        except tweepy.TweepyException as e:
            logger.error(f"Error searching tweets: {e}")
        
        return all_tweets
    
    def collect_all_disasters(
        self, 
        max_per_disaster: int = 1000,
        days_back: int = 7
    ) -> Dict[str, List[Dict]]:
        """
        Collect tweets for all disaster types
        
        Args:
            max_per_disaster: Maximum tweets to collect per disaster type
            days_back: How many days back to search
            
        Returns:
            Dictionary mapping disaster types to tweet lists
        """
        all_data = {}
        disaster_types = self.config['DISASTER_CLASSES']
        
        # Remove 'not_disaster' from collection
        disaster_types = [d for d in disaster_types if d != 'not_disaster']
        
        logger.info(f"Collecting tweets for {len(disaster_types)} disaster types")
        
        for disaster_type in tqdm(disaster_types, desc="Collecting tweets"):
            tweets = self.search_recent_tweets(
                disaster_type=disaster_type,
                max_results=min(max_per_disaster, 100),  # API limit is 100 per request
                days_back=days_back
            )
            
            all_data[disaster_type] = tweets
            
            # Save intermediate results
            self.save_tweets(tweets, disaster_type)
            
            # Rate limiting: sleep between requests
            time.sleep(1)
        
        return all_data
    
    def save_tweets(self, tweets: List[Dict], disaster_type: str):
        """
        Save collected tweets to JSON file
        
        Args:
            tweets: List of tweet dictionaries
            disaster_type: Disaster type for filename
        """
        if not tweets:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"{disaster_type}_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(tweets, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(tweets)} tweets to {filename}")
    
    def load_collected_data(self) -> List[Dict]:
        """
        Load all previously collected tweets
        
        Returns:
            List of all collected tweets
        """
        all_tweets = []
        
        for json_file in self.output_dir.glob("*.json"):
            with open(json_file, 'r', encoding='utf-8') as f:
                tweets = json.load(f)
                all_tweets.extend(tweets)
        
        logger.info(f"Loaded {len(all_tweets)} tweets from {self.output_dir}")
        return all_tweets
    
    def get_collection_statistics(self) -> Dict:
        """
        Get statistics about collected data
        
        Returns:
            Dictionary with collection statistics
        """
        tweets = self.load_collected_data()
        
        stats = {
            'total_tweets': len(tweets),
            'by_disaster_type': {},
            'by_language': {},
            'date_range': {
                'earliest': None,
                'latest': None
            }
        }
        
        # Count by disaster type
        for tweet in tweets:
            disaster_type = tweet.get('disaster_type', 'unknown')
            stats['by_disaster_type'][disaster_type] = \
                stats['by_disaster_type'].get(disaster_type, 0) + 1
            
            # Count by language
            lang = tweet.get('language', 'unknown')
            stats['by_language'][lang] = stats['by_language'].get(lang, 0) + 1
        
        # Get date range
        dates = [tweet['created_at'] for tweet in tweets if tweet.get('created_at')]
        if dates:
            stats['date_range']['earliest'] = min(dates)
            stats['date_range']['latest'] = max(dates)
        
        return stats


def main():
    """Main function to run data collection"""
    # Initialize collector
    collector = TwitterDataCollector()
    
    # Collect data for all disaster types
    print("Starting Twitter data collection...")
    print("Note: This requires valid Twitter API credentials in config/config.yaml")
    print("\nTo get Twitter API access:")
    print("1. Apply at: https://developer.twitter.com/en/apply-for-access")
    print("2. Choose Academic Research or Elevated access")
    print("3. Add your Bearer Token to config/config.yaml")
    print("\n" + "="*70 + "\n")
    
    # Check if bearer token is set
    if collector.config['API_KEYS']['TWITTER_BEARER_TOKEN'] == 'your_bearer_token_here':
        print("ERROR: Please set your Twitter Bearer Token in config/config.yaml")
        print("Current token is placeholder: 'your_bearer_token_here'")
        return
    
    # Collect tweets
    all_data = collector.collect_all_disasters(
        max_per_disaster=1000,
        days_back=7
    )
    
    # Print statistics
    stats = collector.get_collection_statistics()
    print("\n" + "="*70)
    print("COLLECTION COMPLETE")
    print("="*70)
    print(f"Total tweets collected: {stats['total_tweets']}")
    print(f"\nBreakdown by disaster type:")
    for disaster_type, count in stats['by_disaster_type'].items():
        print(f"  {disaster_type}: {count}")
    print(f"\nDate range: {stats['date_range']['earliest']} to {stats['date_range']['latest']}")
    print("="*70)


if __name__ == "__main__":
    main()
