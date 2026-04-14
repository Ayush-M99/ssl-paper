"""
Unit tests for data preprocessing pipeline
"""

import sys
sys.path.insert(0, '.')

import unittest
import json
from pathlib import Path
import yaml

# Import preprocessing modules
from scripts.preprocess_data import TextPreprocessor, ImagePreprocessor, DatasetPreprocessor


class TestTextPreprocessor(unittest.TestCase):
    """Test cases for TextPreprocessor"""
    
    def setUp(self):
        """Set up test configuration"""
        with open('config/config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        self.preprocessor = TextPreprocessor(config)
    
    def test_clean_text_lowercase(self):
        """Test lowercase conversion"""
        text = "EARTHQUAKE ALERT!"
        result = self.preprocessor.clean_text(text)
        self.assertEqual(result, "earthquake alert")
    
    def test_clean_text_remove_urls(self):
        """Test URL removal"""
        text = "Check this out http://example.com #disaster"
        result = self.preprocessor.clean_text(text)
        self.assertNotIn("http", result)
    
    def test_clean_text_mentions(self):
        """Test user mention handling"""
        text = "@user1 @user2 earthquake happening now"
        result = self.preprocessor.clean_text(text)
        self.assertIn("[USER]", result)
        self.assertNotIn("@user", result)
    
    def test_clean_text_hashtags(self):
        """Test hashtag processing"""
        text = "Major #earthquake in #California"
        result = self.preprocessor.clean_text(text)
        # Should keep hashtag content but remove #
        self.assertIn("earthquake", result)
        self.assertIn("california", result)
    
    def test_valid_text(self):
        """Test valid text detection"""
        valid_text = "This is a valid disaster description with enough content"
        self.assertTrue(self.preprocessor.is_valid_text(valid_text))
        
        # Too short
        short_text = "abc"
        self.assertFalse(self.preprocessor.is_valid_text(short_text))
        
        # Empty
        empty_text = ""
        self.assertFalse(self.preprocessor.is_valid_text(empty_text))
    
    def test_extract_keywords(self):
        """Test keyword extraction"""
        text = "Major earthquake causes widespread damage across the region"
        keywords = self.preprocessor.extract_keywords(text)
        
        # Should extract meaningful words
        self.assertIn("earthquake", keywords)
        self.assertIn("damage", keywords)
        
        # Should not include stop words
        self.assertNotIn("the", keywords)


class TestImagePreprocessor(unittest.TestCase):
    """Test cases for ImagePreprocessor"""
    
    def setUp(self):
        """Set up test configuration"""
        with open('config/config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        self.preprocessor = ImagePreprocessor(config)
    
    def test_validate_image_path(self):
        """Test image path validation"""
        # Test non-existent file
        fake_path = "/nonexistent/image.jpg"
        result = self.preprocessor.preprocess_image_path(fake_path)
        self.assertIsNone(result)
        
        # Test invalid extension
        fake_path = "/path/to/file.txt"
        result = self.preprocessor.preprocess_image_path(fake_path)
        self.assertIsNone(result)
    
    def test_get_image_info(self):
        """Test image info extraction"""
        # Create a dummy file for testing
        test_file = Path("test_image.jpg")
        test_file.touch()
        
        try:
            info = self.preprocessor.get_image_info(str(test_file))
            self.assertTrue(info['exists'])
            self.assertGreater(info['size_bytes'], 0)
            self.assertEqual(info['format'], '.jpg')
        finally:
            # Clean up
            if test_file.exists():
                test_file.unlink()


class TestDatasetPreprocessor(unittest.TestCase):
    """Test cases for DatasetPreprocessor"""
    
    def setUp(self):
        """Set up test configuration and sample data"""
        self.preprocessor = DatasetPreprocessor()
        
        # Create sample data
        self.sample_data = [
            {
                'id': 'test_1',
                'text': 'Major #earthquake strikes city! @user1 check this http://news.com',
                'disaster_type': 'earthquake',
                'created_at': '2024-01-15T12:00:00'
            },
            {
                'id': 'test_2',
                'text': 'abc',  # Too short, should be filtered
                'disaster_type': 'flood',
                'created_at': '2024-01-15T13:00:00'
            },
            {
                'id': 'test_3',
                'text': 'Severe flooding in downtown area, evacuations underway',
                'disaster_type': 'flood',
                'created_at': '2024-01-15T14:00:00'
            }
        ]
    
    def test_preprocess_sample(self):
        """Test single sample preprocessing"""
        sample = self.sample_data[0]
        result = self.preprocessor.preprocess_sample(sample)
        
        # Check that sample was processed
        self.assertIsNotNone(result)
        self.assertTrue(result['preprocessed'])
        self.assertTrue(result['has_text'])
        
        # Check text was cleaned
        self.assertIn('text', result)
        self.assertNotIn('http', result['text'])
    
    def test_preprocess_invalid_sample(self):
        """Test that invalid samples are filtered"""
        sample = self.sample_data[1]  # Too short text
        result = self.preprocessor.preprocess_sample(sample)
        
        # Should return None for invalid sample
        self.assertIsNone(result)
    
    def test_calculate_statistics(self):
        """Test statistics calculation"""
        processed_data = []
        for sample in self.sample_data:
            result = self.preprocessor.preprocess_sample(sample)
            if result:
                processed_data.append(result)
        
        stats = self.preprocessor.calculate_statistics(processed_data)
        
        # Check statistics structure
        self.assertIn('total_samples', stats)
        self.assertIn('by_disaster_type', stats)
        self.assertGreater(stats['total_samples'], 0)


class TestEndToEnd(unittest.TestCase):
    """End-to-end integration tests"""
    
    def test_full_pipeline(self):
        """Test complete preprocessing pipeline"""
        # Create test data file
        test_data = [
            {
                'id': 'e2e_1',
                'text': 'Earthquake detected in region, magnitude 6.5',
                'disaster_type': 'earthquake',
                'source': 'test'
            },
            {
                'id': 'e2e_2',
                'text': 'Wildfire spreading rapidly, evacuations ordered',
                'disaster_type': 'wildfire',
                'source': 'test'
            }
        ]
        
        # Save test data
        test_dir = Path('data/test_temp')
        test_dir.mkdir(parents=True, exist_ok=True)
        
        input_file = test_dir / 'test_input.json'
        with open(input_file, 'w') as f:
            json.dump(test_data, f)
        
        try:
            # Run preprocessing
            preprocessor = DatasetPreprocessor()
            output_file = test_dir / 'test_output.json'
            
            stats = preprocessor.preprocess_dataset(input_file, output_file)
            
            # Verify output exists
            self.assertTrue(output_file.exists())
            
            # Load and verify output
            with open(output_file, 'r') as f:
                processed = json.load(f)
            
            self.assertGreater(len(processed), 0)
            self.assertEqual(stats['total_samples'], len(processed))
            
        finally:
            # Clean up test files
            import shutil
            if test_dir.exists():
                shutil.rmtree(test_dir)


def run_tests():
    """Run all tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestTextPreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestImagePreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestDatasetPreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEnd))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
