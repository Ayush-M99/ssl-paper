"""
Download and Prepare Public Disaster Datasets
Downloads CrisisMMD, CrisisNLP, and other public datasets for disaster classification
"""

import os
import json
import requests
import zipfile
import tarfile
from pathlib import Path
import pandas as pd
import yaml
import logging
from tqdm import tqdm
from typing import Dict, List, Optional
import shutil

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PublicDatasetDownloader:
    """Downloads and prepares public disaster datasets"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the dataset downloader"""
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup directories
        self.raw_data_dir = Path(self.config['PATHS']['RAW_DATA'])
        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Public Dataset Downloader initialized")
    
    def download_file(self, url: str, output_path: Path, chunk_size: int = 8192):
        """
        Download a file with progress bar
        
        Args:
            url: URL to download from
            output_path: Path to save the file
            chunk_size: Download chunk size in bytes
        """
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=output_path.name) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            logger.info(f"Downloaded: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            return False
    
    def extract_archive(self, archive_path: Path, extract_to: Path):
        """
        Extract zip or tar archive
        
        Args:
            archive_path: Path to archive file
            extract_to: Directory to extract to
        """
        try:
            if archive_path.suffix == '.zip':
                with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_to)
            elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
                with tarfile.open(archive_path, 'r:*') as tar_ref:
                    tar_ref.extractall(extract_to)
            
            logger.info(f"Extracted: {archive_path} to {extract_to}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to extract {archive_path}: {e}")
            return False
    
    def download_crisismmd(self):
        """
        Download CrisisMMD dataset
        
        CrisisMMD is a multimodal Twitter dataset from natural disasters
        Citation: Alam et al., 2018
        """
        logger.info("=" * 70)
        logger.info("DOWNLOADING CRISISMMD DATASET")
        logger.info("=" * 70)
        
        dataset_dir = self.raw_data_dir / 'CrisisMMD'
        dataset_dir.mkdir(exist_ok=True)
        
        # CrisisMMD dataset URLs (update these with actual URLs)
        # Note: You may need to request access from the authors
        # Visit: https://crisisnlp.qcri.org/crisismmd
        
        print("\nCrisisMMD Dataset Information:")
        print("-" * 70)
        print("The CrisisMMD dataset requires manual download.")
        print("\nSteps to obtain the dataset:")
        print("1. Visit: https://crisisnlp.qcri.org/crisismmd")
        print("2. Fill out the request form")
        print("3. Download the dataset files")
        print("4. Place the files in:", dataset_dir)
        print("\nExpected files:")
        print("  - task_informative_text_img_train.tsv")
        print("  - task_informative_text_img_dev.tsv")
        print("  - task_informative_text_img_test.tsv")
        print("  - Images folder")
        print("-" * 70)
        
        # Check if dataset already exists
        expected_files = [
            'task_informative_text_img_train.tsv',
            'task_informative_text_img_dev.tsv',
            'task_informative_text_img_test.tsv'
        ]
        
        existing_files = [f for f in expected_files if (dataset_dir / f).exists()]
        
        if len(existing_files) == len(expected_files):
            logger.info("[OK] CrisisMMD dataset files found!")
            return True
        else:
            logger.warning(f"[MISSING] {len(expected_files) - len(existing_files)} files")
            return False
    
    def download_crisisnlp(self):
        """
        Download CrisisNLP dataset
        
        CrisisNLP contains labeled crisis-related tweets
        """
        logger.info("=" * 70)
        logger.info("DOWNLOADING CRISISNLP DATASET")
        logger.info("=" * 70)
        
        dataset_dir = self.raw_data_dir / 'CrisisNLP'
        dataset_dir.mkdir(exist_ok=True)
        
        print("\nCrisisNLP Dataset Information:")
        print("-" * 70)
        print("The CrisisNLP dataset is available at:")
        print("https://crisisnlp.qcri.org/")
        print("\nThis dataset contains labeled tweets from various crisis events.")
        print("Download and place files in:", dataset_dir)
        print("-" * 70)
        
        # Check if dataset exists
        if any(dataset_dir.glob('*.tsv')) or any(dataset_dir.glob('*.csv')):
            logger.info("[OK] CrisisNLP dataset files found!")
            return True
        else:
            logger.warning("[MISSING] No CrisisNLP files found")
            return False
    
    def create_sample_dataset(self):
        """
        Create a small sample dataset for testing
        This allows you to test the pipeline before getting real data
        """
        logger.info("Creating sample dataset for testing...")
        
        sample_dir = self.raw_data_dir / 'sample_data'
        sample_dir.mkdir(exist_ok=True)
        
        # Create sample data
        sample_data = []
        
        disaster_types = ['earthquake', 'flood', 'wildfire', 'hurricane']
        sample_texts = {
            'earthquake': [
                "Just felt a massive earthquake! Buildings shaking!",
                "Earthquake tremors felt across the city",
                "7.2 magnitude quake strikes, stay safe everyone"
            ],
            'flood': [
                "Severe flooding in downtown area, roads impassable",
                "Water levels rising rapidly, evacuation needed",
                "Flood waters reaching second floor"
            ],
            'wildfire': [
                "Wildfire spreading fast, smoke visible for miles",
                "Forest fire burning out of control",
                "Evacuating due to approaching wildfire"
            ],
            'hurricane': [
                "Hurricane making landfall, strong winds and rain",
                "Category 4 hurricane approaching coast",
                "Storm surge flooding coastal areas"
            ]
        }
        
        for disaster_type in disaster_types:
            for i, text in enumerate(sample_texts[disaster_type]):
                sample_data.append({
                    'id': f"{disaster_type}_{i}",
                    'text': text,
                    'disaster_type': disaster_type,
                    'has_image': True,
                    'image_path': f"sample_images/{disaster_type}_{i}.jpg",
                    'created_at': '2024-01-15T12:00:00',
                    'source': 'sample_data'
                })
        
        # Save to JSON
        sample_file = sample_dir / 'sample_dataset.json'
        with open(sample_file, 'w') as f:
            json.dump(sample_data, f, indent=2)
        
        logger.info(f"[SUCCESS] Created sample dataset: {sample_file}")
        logger.info(f"  Total samples: {len(sample_data)}")
        
        return True
    
    def download_all_datasets(self):
        """Download all configured public datasets"""
        logger.info("Starting download of all public datasets...")
        
        results = {
            'CrisisMMD': self.download_crisismmd(),
            'CrisisNLP': self.download_crisisnlp(),
            'Sample': self.create_sample_dataset()
        }
        
        # Print summary
        print("\n" + "=" * 70)
        print("DATASET DOWNLOAD SUMMARY")
        print("=" * 70)
        for dataset, success in results.items():
            status = "[OK] Available" if success else "[X] Not available"
            print(f"{dataset}: {status}")
        print("=" * 70)
        
        return results
    
    def prepare_unified_dataset(self):
        """
        Prepare a unified dataset from all available sources
        Combines data from different sources into a consistent format
        """
        logger.info("Preparing unified dataset...")
        
        all_data = []
        
        # Load CrisisMMD if available
        crisismmd_dir = self.raw_data_dir / 'CrisisMMD'
        if crisismmd_dir.exists():
            logger.info("Loading CrisisMMD data...")
            # Load and process CrisisMMD files
            # (Implementation depends on actual file format)
        
        # Load sample data
        sample_file = self.raw_data_dir / 'sample_data' / 'sample_dataset.json'
        if sample_file.exists():
            logger.info("Loading sample data...")
            with open(sample_file, 'r') as f:
                sample_data = json.load(f)
                all_data.extend(sample_data)
        
        # Save unified dataset
        if all_data:
            output_file = self.processed_data_dir / 'unified_dataset.json'
            with open(output_file, 'w') as f:
                json.dump(all_data, f, indent=2)
            
            logger.info(f"[SUCCESS] Created unified dataset: {output_file}")
            logger.info(f"  Total samples: {len(all_data)}")
            
            # Create statistics
            stats = self.get_dataset_statistics(all_data)
            stats_file = self.processed_data_dir / 'dataset_statistics.json'
            with open(stats_file, 'w') as f:
                json.dump(stats, f, indent=2)
            
            return True
        else:
            logger.warning("No data available to create unified dataset")
            return False
    
    def get_dataset_statistics(self, data: List[Dict]) -> Dict:
        """
        Calculate statistics for the dataset
        
        Args:
            data: List of data samples
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_samples': len(data),
            'by_disaster_type': {},
            'with_images': sum(1 for d in data if d.get('has_image', False)),
            'sources': {}
        }
        
        for sample in data:
            # Count by disaster type
            disaster_type = sample.get('disaster_type', 'unknown')
            stats['by_disaster_type'][disaster_type] = \
                stats['by_disaster_type'].get(disaster_type, 0) + 1
            
            # Count by source
            source = sample.get('source', 'unknown')
            stats['sources'][source] = stats['sources'].get(source, 0) + 1
        
        return stats


def main():
    """Main function to download datasets"""
    print("=" * 70)
    print("DISASTER CLASSIFICATION - DATASET DOWNLOADER")
    print("=" * 70)
    print("\nThis script downloads public disaster datasets.")
    print("\nNote: Some datasets require manual download due to")
    print("licensing restrictions. Follow the instructions provided.\n")
    
    # Initialize downloader
    downloader = PublicDatasetDownloader()
    
    # Download all datasets
    results = downloader.download_all_datasets()
    
    # Prepare unified dataset
    print("\nPreparing unified dataset...")
    downloader.prepare_unified_dataset()
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("1. For datasets marked as 'Not available':")
    print("   - Follow the instructions provided above")
    print("   - Download and place files in the specified directories")
    print("\n2. Once datasets are downloaded, run:")
    print("   python scripts/preprocess_data.py")
    print("\n3. To start collecting Twitter data:")
    print("   python scripts/collect_twitter_data.py")
    print("=" * 70)


if __name__ == "__main__":
    main()