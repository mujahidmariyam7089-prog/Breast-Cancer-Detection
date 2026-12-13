#!/usr/bin/env python
"""
Setup script for CBIS-DDSM Breast Cancer Detection Project
Run this after installing requirements.txt
"""
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"📦 {description}")
    print(f"{'='*60}")
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Error: {result.stderr}")
        return False
    print(result.stdout)
    return True


def check_kaggle_credentials():
    """Check if kaggle.json exists."""
    home = Path.home()
    kaggle_path = home / ".kaggle" / "kaggle.json"
    if kaggle_path.exists():
        print(f"✅ Found kaggle.json at {kaggle_path}")
        return True
    else:
        print(f"❌ kaggle.json not found at {kaggle_path}")
        print("\n📋 To set up Kaggle credentials:")
        print("1. Go to https://www.kaggle.com/settings")
        print("2. Click 'Create New API Token' - downloads kaggle.json")
        print(f"3. Place it at: {kaggle_path}")
        print("4. On Windows, ensure the folder is: C:\\Users\\<your-username>\\.kaggle\\")
        return False


def create_project_structure():
    """Create the project directory structure."""
    dirs = [
        "data/cbis-ddsm",
        "data/cbis-ddsm/csv",
        "data/cbis-ddsm/jpeg",
        "data/cbis-ddsm/dicom",
        "notebooks",
        "src",
        "src/data",
        "src/models",
        "src/training",
        "src/evaluation",
        "src/visualization",
        "configs",
        "outputs",
        "outputs/models",
        "outputs/logs",
        "outputs/figures",
        "splits",
    ]

    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"📁 Created: {d}")


def download_dataset():
    """Download CBIS-DDSM from Kaggle."""
    cmd = "kaggle datasets download -d awsaf49/cbis-ddsm-breast-cancer-image-dataset -p data/cbis-ddsm --unzip"
    return run_cmd(cmd, "Downloading CBIS-DDSM from Kaggle")


def verify_dataset():
    """Verify the downloaded dataset structure."""
    data_dir = Path("data/cbis-ddsm")

    print("\n🔍 Verifying dataset structure...")
    for root, dirs, files in os.walk(data_dir):
        level = root.replace(str(data_dir), "").count(os.sep)
        indent = " " * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = " " * 2 * (level + 1)
        for f in files[:5]:  # Show first 5 files per dir
            print(f"{subindent}{f}")
        if len(files) > 5:
            print(f"{subindent}... and {len(files) - 5} more files")


def main():
    print("🚀 CBIS-DDSM Breast Cancer Detection - Environment Setup")
    print("=" * 60)

    # 1. Create project structure
    create_project_structure()

    # 2. Check Kaggle credentials
    if not check_kaggle_credentials():
        print("\n⚠️  Please set up kaggle.json and re-run this script.")
        sys.exit(1)

    # 3. Download dataset
    if not download_dataset():
        print("\n❌ Dataset download failed. Check your Kaggle credentials and internet.")
        sys.exit(1)

    # 4. Verify
    verify_dataset()

    print("\n" + "=" * 60)
    print("✅ Setup complete!")
    print("\nNext steps:")
    print("1. Explore the CSV files in data/cbis-ddsm/csv/")
    print("2. Run: python notebooks/01_explore_data.ipynb (we'll create this)")
    print("3. Check the README.md for project overview")


if __name__ == "__main__":
    main()