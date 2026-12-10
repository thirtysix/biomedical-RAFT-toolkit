#!/usr/bin/env python3
"""
Download PubMedQA dataset from HuggingFace.

This script downloads all subsets of PubMedQA:
- pqa_labeled: 1,000 expert-annotated examples
- pqa_artificial: 211,300 auto-generated examples
- pqa_unlabeled: 61,200 unlabeled examples
"""

import argparse
import os
from pathlib import Path

from datasets import load_dataset


def download_pubmedqa(output_dir: str, subsets: list = None):
    """
    Download PubMedQA datasets.

    Args:
        output_dir: Directory to save datasets
        subsets: List of subsets to download. Default: all subsets
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    available_subsets = {
        "pqa_labeled": "Expert-annotated (1,000 examples)",
        "pqa_artificial": "Auto-generated (211,300 examples)",
        "pqa_unlabeled": "Unlabeled (61,200 examples)"
    }

    if subsets is None:
        subsets = list(available_subsets.keys())

    print("=" * 70)
    print("Downloading PubMedQA Dataset")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Subsets: {subsets}")
    print("=" * 70)

    for subset in subsets:
        if subset not in available_subsets:
            print(f"Warning: Unknown subset '{subset}', skipping...")
            continue

        print(f"\nDownloading {subset}: {available_subsets[subset]}")

        try:
            dataset = load_dataset("qiaojin/PubMedQA", subset)

            # Save to disk
            subset_path = output_path / subset
            dataset.save_to_disk(str(subset_path))

            # Print statistics
            for split_name, split_data in dataset.items():
                print(f"  {split_name}: {len(split_data):,} examples")

            # Show sample
            sample = dataset[list(dataset.keys())[0]][0]
            print(f"\n  Sample fields: {list(sample.keys())}")

        except Exception as e:
            print(f"Error downloading {subset}: {e}")
            continue

    print("\n" + "=" * 70)
    print("Download complete!")
    print("=" * 70)

    # Show what was downloaded
    print("\nDownloaded datasets:")
    for subset_dir in output_path.iterdir():
        if subset_dir.is_dir():
            print(f"  - {subset_dir.name}")


def explore_dataset(dataset_path: str):
    """
    Explore a downloaded PubMedQA dataset.

    Args:
        dataset_path: Path to saved dataset
    """
    from datasets import load_from_disk

    print(f"\nExploring: {dataset_path}")
    dataset = load_from_disk(dataset_path)

    print(f"Splits: {list(dataset.keys())}")

    for split_name, split_data in dataset.items():
        print(f"\n{split_name}:")
        print(f"  Examples: {len(split_data):,}")
        print(f"  Features: {split_data.features}")

        # Show first example
        sample = split_data[0]
        print(f"\n  First example:")
        for key, value in sample.items():
            if isinstance(value, str) and len(value) > 100:
                print(f"    {key}: {value[:100]}...")
            elif isinstance(value, list) and len(value) > 3:
                print(f"    {key}: [{value[0]}, ... ({len(value)} items)]")
            else:
                print(f"    {key}: {value}")


def main():
    parser = argparse.ArgumentParser(
        description="Download PubMedQA dataset from HuggingFace"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/raw/pubmedqa",
        help="Directory to save datasets"
    )

    parser.add_argument(
        "--subsets",
        type=str,
        nargs="+",
        default=None,
        choices=["pqa_labeled", "pqa_artificial", "pqa_unlabeled"],
        help="Subsets to download (default: all)"
    )

    parser.add_argument(
        "--explore",
        action="store_true",
        help="Explore downloaded datasets after downloading"
    )

    args = parser.parse_args()

    # Download
    download_pubmedqa(args.output_dir, args.subsets)

    # Optionally explore
    if args.explore:
        output_path = Path(args.output_dir)
        for subset_dir in output_path.iterdir():
            if subset_dir.is_dir():
                explore_dataset(str(subset_dir))


if __name__ == "__main__":
    main()
