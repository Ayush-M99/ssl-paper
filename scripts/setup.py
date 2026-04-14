#!/usr/bin/env python3
"""
Setup script for Disaster Classification System
Helps users get started quickly by checking dependencies and setting up the environment
"""

import sys
import subprocess
import os
from pathlib import Path
import shutil


def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def print_step(step_num, text):
    """Print formatted step"""
    print(f"\n[{step_num}] {text}")


def check_python_version():
    """Check if Python version is compatible"""
    print_step(1, "Checking Python version...")
    
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python {version.major}.{version.minor} detected")
        print("   This project requires Python 3.8 or higher")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True


def check_dependencies():
    """Check if key dependencies are installed"""
    print_step(2, "Checking key dependencies...")
    
    dependencies = {
        'pip': 'pip',
        'git': 'git'
    }
    
    all_installed = True
    
    for name, command in dependencies.items():
        if shutil.which(command):
            print(f"✅ {name} is installed")
        else:
            print(f"❌ {name} is NOT installed")
            all_installed = False
    
    return all_installed


def create_directories():
    """Create necessary directories"""
    print_step(3, "Creating project directories...")
    
    directories = [
        'data/raw/twitter',
        'data/raw/CrisisMMD',
        'data/raw/CrisisNLP',
        'data/raw/sample_data',
        'data/processed/splits',
        'data/annotations',
        'models/checkpoints',
        'models/trained',
        'logs',
        'results',
        'notebooks'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {directory}")
    
    return True


def setup_gitignore():
    """Create .gitignore file"""
    print_step(4, "Setting up .gitignore...")
    
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Jupyter Notebook
.ipynb_checkpoints

# Environment variables
.env

# Data files
data/raw/*
!data/raw/.gitkeep
data/processed/*
!data/processed/.gitkeep

# Model files
models/checkpoints/*
!models/checkpoints/.gitkeep
models/trained/*
!models/trained/.gitkeep
*.pth
*.pt
*.h5
*.ckpt

# Logs
logs/*
!logs/.gitkeep
*.log

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Large files
*.zip
*.tar.gz
*.tar
*.gz
"""
    
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    
    print("✅ .gitignore created")
    return True


def setup_env_file():
    """Setup .env file from template"""
    print_step(5, "Setting up environment file...")
    
    if Path('.env').exists():
        print("⚠️  .env file already exists, skipping")
        return True
    
    if Path('.env.template').exists():
        shutil.copy('.env.template', '.env')
        print("✅ Created .env from template")
        print("   Please edit .env with your API credentials")
        return True
    else:
        print("❌ .env.template not found")
        return False


def install_requirements():
    """Install Python requirements"""
    print_step(6, "Installing Python requirements...")
    print("   This may take a few minutes...")
    
    try:
        # Check if requirements.txt exists
        if not Path('requirements.txt').exists():
            print("❌ requirements.txt not found")
            return False
        
        # Ask user if they want to install
        response = input("\nInstall Python packages now? (y/n): ").lower()
        if response != 'y':
            print("⏭️  Skipped package installation")
            print("   Run manually: pip install -r requirements.txt")
            return True
        
        # Install requirements
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ])
        
        print("✅ Requirements installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False


def download_spacy_model():
    """Download spaCy language model"""
    print_step(7, "Downloading spaCy language model...")
    
    try:
        response = input("\nDownload spaCy English model? (y/n): ").lower()
        if response != 'y':
            print("⏭️  Skipped spaCy model download")
            return True
        
        subprocess.check_call([
            sys.executable, '-m', 'spacy', 'download', 'en_core_web_sm'
        ])
        
        print("✅ spaCy model downloaded")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to download spaCy model: {e}")
        print("   Run manually: python -m spacy download en_core_web_sm")
        return False


def print_next_steps():
    """Print next steps for the user"""
    print_header("SETUP COMPLETE! 🎉")
    
    print("\n📋 NEXT STEPS:\n")
    
    print("1. Configure your API credentials:")
    print("   - Edit .env file with your Twitter/Instagram/Reddit API keys")
    print("   - See .env.template for all required variables\n")
    
    print("2. Download public datasets:")
    print("   python scripts/download_datasets.py\n")
    
    print("3. (Optional) Collect Twitter data:")
    print("   python scripts/collect_twitter_data.py\n")
    
    print("4. Preprocess data:")
    print("   python scripts/preprocess_data.py\n")
    
    print("5. Start training models (Coming in Phase 2)")
    
    print("\n📚 DOCUMENTATION:")
    print("   - README.md - Project overview and quick start")
    print("   - config/config.yaml - Main configuration file")
    print("   - disaster_classification_comprehensive_prompt.md - Detailed guide")
    
    print("\n💡 TIPS:")
    print("   - Use Jupyter notebooks for experimentation")
    print("   - Check logs/ directory for debugging")
    print("   - Read the comprehensive prompt for full implementation details")
    
    print("\n" + "=" * 70)


def main():
    """Main setup function"""
    print_header("DISASTER CLASSIFICATION SYSTEM - SETUP")
    print("\nThis script will set up your development environment.")
    print("Press Ctrl+C at any time to cancel.\n")
    
    try:
        # Run setup steps
        steps = [
            ("Python version", check_python_version),
            ("Dependencies", check_dependencies),
            ("Directories", create_directories),
            (".gitignore", setup_gitignore),
            ("Environment file", setup_env_file),
            ("Python packages", install_requirements),
            ("spaCy model", download_spacy_model),
        ]
        
        results = []
        for step_name, step_func in steps:
            success = step_func()
            results.append((step_name, success))
        
        # Print summary
        print_header("SETUP SUMMARY")
        
        all_success = True
        for step_name, success in results:
            status = "✅" if success else "❌"
            print(f"{status} {step_name}")
            if not success:
                all_success = False
        
        if all_success:
            print_next_steps()
        else:
            print("\n⚠️  Some steps failed. Please fix the issues and run setup again.")
            print("   You can also complete the setup manually following README.md")
        
    except KeyboardInterrupt:
        print("\n\n❌ Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Setup failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
