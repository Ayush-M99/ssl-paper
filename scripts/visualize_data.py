"""
Data Visualization Script
Generates plots and statistics to understand the disaster classification dataset
"""

import json
import yaml
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class DataVisualizer:
    """Create visualizations for disaster classification data"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the visualizer"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.processed_data_dir = Path(self.config['PATHS']['PROCESSED_DATA'])
        self.output_dir = Path('results/visualizations')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Data Visualizer initialized")
    
    def load_data(self, data_file: str = 'preprocessed_dataset.json'):
        """Load preprocessed data"""
        file_path = self.processed_data_dir / data_file
        
        if not file_path.exists():
            logger.error(f"Data file not found: {file_path}")
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"Loaded {len(data)} samples from {file_path}")
        return data
    
    def plot_disaster_distribution(self, data):
        """Plot distribution of disaster types"""
        disaster_counts = Counter(d['disaster_type'] for d in data)
        
        plt.figure(figsize=(12, 6))
        disasters = list(disaster_counts.keys())
        counts = list(disaster_counts.values())
        
        # Create bar plot
        bars = plt.bar(disasters, counts, color='steelblue', edgecolor='navy')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.xlabel('Disaster Type', fontsize=12, fontweight='bold')
        plt.ylabel('Number of Samples', fontsize=12, fontweight='bold')
        plt.title('Distribution of Disaster Types in Dataset', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save plot
        output_file = self.output_dir / 'disaster_distribution.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot: {output_file}")
        plt.close()
    
    def plot_text_length_distribution(self, data):
        """Plot distribution of text lengths"""
        text_lengths = [len(d['text']) for d in data if 'text' in d]
        
        if not text_lengths:
            logger.warning("No text data found")
            return
        
        plt.figure(figsize=(12, 6))
        
        # Create histogram
        plt.hist(text_lengths, bins=50, color='coral', edgecolor='darkred', alpha=0.7)
        
        # Add mean and median lines
        mean_length = sum(text_lengths) / len(text_lengths)
        median_length = sorted(text_lengths)[len(text_lengths)//2]
        
        plt.axvline(mean_length, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_length:.1f}')
        plt.axvline(median_length, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_length:.1f}')
        
        plt.xlabel('Text Length (characters)', fontsize=12, fontweight='bold')
        plt.ylabel('Frequency', fontsize=12, fontweight='bold')
        plt.title('Distribution of Text Lengths', fontsize=14, fontweight='bold')
        plt.legend()
        plt.tight_layout()
        
        # Save plot
        output_file = self.output_dir / 'text_length_distribution.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot: {output_file}")
        plt.close()
    
    def plot_modality_distribution(self, data):
        """Plot distribution of data modalities (text, image, both)"""
        modalities = {
            'Text Only': sum(1 for d in data if d.get('has_text') and not d.get('has_image')),
            'Image Only': sum(1 for d in data if d.get('has_image') and not d.get('has_text')),
            'Both': sum(1 for d in data if d.get('has_text') and d.get('has_image')),
            'Neither': sum(1 for d in data if not d.get('has_text') and not d.get('has_image'))
        }
        
        # Remove categories with 0 count
        modalities = {k: v for k, v in modalities.items() if v > 0}
        
        plt.figure(figsize=(10, 8))
        
        # Create pie chart
        colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
        explode = [0.05] * len(modalities)
        
        wedges, texts, autotexts = plt.pie(
            modalities.values(),
            labels=modalities.keys(),
            autopct='%1.1f%%',
            colors=colors[:len(modalities)],
            explode=explode,
            shadow=True,
            startangle=90
        )
        
        # Enhance text
        for text in texts:
            text.set_fontsize(12)
            text.set_fontweight('bold')
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontsize(11)
            autotext.set_fontweight('bold')
        
        plt.title('Data Modality Distribution', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        output_file = self.output_dir / 'modality_distribution.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot: {output_file}")
        plt.close()
    
    def plot_source_distribution(self, data):
        """Plot distribution of data sources"""
        sources = Counter(d.get('source', 'unknown') for d in data)
        
        plt.figure(figsize=(10, 6))
        
        source_names = list(sources.keys())
        source_counts = list(sources.values())
        
        # Create horizontal bar plot
        bars = plt.barh(source_names, source_counts, color='mediumseagreen', edgecolor='darkgreen')
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{int(width)}',
                    ha='left', va='center', fontsize=10, fontweight='bold')
        
        plt.xlabel('Number of Samples', fontsize=12, fontweight='bold')
        plt.ylabel('Data Source', fontsize=12, fontweight='bold')
        plt.title('Distribution of Data Sources', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        output_file = self.output_dir / 'source_distribution.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plot: {output_file}")
        plt.close()
    
    def create_summary_report(self, data):
        """Create a text summary report"""
        report = []
        report.append("=" * 70)
        report.append("DATASET SUMMARY REPORT")
        report.append("=" * 70)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nTotal Samples: {len(data)}")
        
        # Disaster type breakdown
        disaster_counts = Counter(d['disaster_type'] for d in data)
        report.append("\n\nDisaster Type Breakdown:")
        report.append("-" * 70)
        for disaster_type, count in sorted(disaster_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(data)) * 100
            report.append(f"  {disaster_type:20s}: {count:4d} ({percentage:5.1f}%)")
        
        # Modality statistics
        text_only = sum(1 for d in data if d.get('has_text') and not d.get('has_image'))
        image_only = sum(1 for d in data if d.get('has_image') and not d.get('has_text'))
        both = sum(1 for d in data if d.get('has_text') and d.get('has_image'))
        
        report.append("\n\nModality Statistics:")
        report.append("-" * 70)
        report.append(f"  Text Only:  {text_only:4d} ({text_only/len(data)*100:5.1f}%)")
        report.append(f"  Image Only: {image_only:4d} ({image_only/len(data)*100:5.1f}%)")
        report.append(f"  Both:       {both:4d} ({both/len(data)*100:5.1f}%)")
        
        # Text statistics
        texts = [d['text'] for d in data if 'text' in d]
        if texts:
            text_lengths = [len(t) for t in texts]
            report.append("\n\nText Statistics:")
            report.append("-" * 70)
            report.append(f"  Samples with text: {len(texts)}")
            report.append(f"  Average length:    {sum(text_lengths)/len(text_lengths):.1f} characters")
            report.append(f"  Min length:        {min(text_lengths)} characters")
            report.append(f"  Max length:        {max(text_lengths)} characters")
        
        # Source statistics
        sources = Counter(d.get('source', 'unknown') for d in data)
        report.append("\n\nData Sources:")
        report.append("-" * 70)
        for source, count in sorted(sources.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(data)) * 100
            report.append(f"  {source:20s}: {count:4d} ({percentage:5.1f}%)")
        
        report.append("\n" + "=" * 70)
        
        # Save report
        report_text = "\n".join(report)
        output_file = self.output_dir / 'summary_report.txt'
        with open(output_file, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Saved report: {output_file}")
        
        # Also print to console
        print(report_text)
    
    def generate_all_visualizations(self):
        """Generate all visualizations"""
        logger.info("Generating all visualizations...")
        
        # Load data
        data = self.load_data()
        if not data:
            logger.error("No data available for visualization")
            return
        
        # Generate plots
        self.plot_disaster_distribution(data)
        self.plot_text_length_distribution(data)
        self.plot_modality_distribution(data)
        self.plot_source_distribution(data)
        
        # Generate summary report
        self.create_summary_report(data)
        
        logger.info(f"All visualizations saved to: {self.output_dir}")


def main():
    """Main function"""
    print("=" * 70)
    print("DISASTER CLASSIFICATION - DATA VISUALIZATION")
    print("=" * 70)
    
    # Create visualizer
    visualizer = DataVisualizer()
    
    # Generate visualizations
    visualizer.generate_all_visualizations()
    
    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE!")
    print("=" * 70)
    print(f"\nCheck the following directory for results:")
    print(f"  {visualizer.output_dir}")
    print("\nGenerated files:")
    print("  - disaster_distribution.png")
    print("  - text_length_distribution.png")
    print("  - modality_distribution.png")
    print("  - source_distribution.png")
    print("  - summary_report.txt")
    print("=" * 70)


if __name__ == "__main__":
    main()
