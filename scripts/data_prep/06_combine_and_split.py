#!/usr/bin/env python3
"""
Combine multiple RAFT datasets and create final train/validation/test splits.

This script:
1. Loads all RAFT datasets (PubMedQA, BioASQ, synthetic)
2. Deduplicates examples
3. Creates stratified splits maintaining oracle ratio
4. Saves final combined dataset
"""

import argparse
import hashlib
import random
from pathlib import Path
from typing import Dict, List, Set

from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from tqdm import tqdm


def compute_hash(example: Dict) -> str:
    """
    Compute hash for deduplication.

    Args:
        example: RAFT example dict

    Returns:
        Hash string
    """
    # Hash based on question (primary) and source
    key = f"{example.get('question', '')}"
    return hashlib.md5(key.encode()).hexdigest()


def deduplicate(examples: List[Dict]) -> List[Dict]:
    """
    Remove duplicate examples.

    Args:
        examples: List of examples

    Returns:
        Deduplicated list
    """
    seen: Set[str] = set()
    unique = []

    for ex in examples:
        h = compute_hash(ex)
        if h not in seen:
            seen.add(h)
            unique.append(ex)

    return unique


def stratified_split(
    examples: List[Dict],
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05
) -> Dict[str, List[Dict]]:
    """
    Create stratified splits maintaining oracle ratio.

    Args:
        examples: List of examples
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio

    Returns:
        Dict with 'train', 'validation', 'test' splits
    """
    # Separate by oracle presence
    with_oracle = [ex for ex in examples if ex.get('has_oracle', True)]
    without_oracle = [ex for ex in examples if not ex.get('has_oracle', True)]

    random.shuffle(with_oracle)
    random.shuffle(without_oracle)

    def split_list(lst, train_r, val_r):
        n = len(lst)
        train_end = int(n * train_r)
        val_end = int(n * (train_r + val_r))
        return lst[:train_end], lst[train_end:val_end], lst[val_end:]

    # Split each group
    oracle_train, oracle_val, oracle_test = split_list(with_oracle, train_ratio, val_ratio)
    no_oracle_train, no_oracle_val, no_oracle_test = split_list(without_oracle, train_ratio, val_ratio)

    # Combine
    train = oracle_train + no_oracle_train
    val = oracle_val + no_oracle_val
    test = oracle_test + no_oracle_test

    # Shuffle each split
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    return {
        'train': train,
        'validation': val,
        'test': test
    }


def main():
    parser = argparse.ArgumentParser(
        description="Combine and split RAFT datasets"
    )

    parser.add_argument(
        "--input_dirs",
        type=str,
        nargs="+",
        default=[
            "./data/processed/raft_training/pqa_artificial",
            "./data/processed/raft_training/pqa_labeled",
            "./data/processed/raft_training_bioasq",
            "./data/processed/raft_synthetic"
        ],
        help="Directories containing RAFT datasets"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/processed/raft_final",
        help="Output directory for combined dataset"
    )

    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Training set ratio"
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.05,
        help="Validation set ratio"
    )

    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.05,
        help="Test set ratio"
    )

    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum total examples (for testing)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()
    random.seed(args.seed)

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Combining RAFT Datasets")
    print("=" * 70)

    all_examples = []
    source_stats = {}

    for input_dir in args.input_dirs:
        input_path = Path(input_dir)
        if not input_path.exists():
            print(f"Skipping (not found): {input_path}")
            continue

        print(f"\nLoading: {input_path}")

        try:
            dataset = load_from_disk(str(input_path))

            count = 0
            for split_name, split_data in dataset.items():
                for ex in split_data:
                    all_examples.append(ex)
                    count += 1

            source = input_path.name
            source_stats[source] = count
            print(f"  Loaded {count} examples")

        except Exception as e:
            print(f"  Error loading: {e}")

    print(f"\nTotal loaded: {len(all_examples)}")

    # Deduplicate
    print("\nDeduplicating...")
    before_dedup = len(all_examples)
    all_examples = deduplicate(all_examples)
    after_dedup = len(all_examples)
    print(f"  Removed {before_dedup - after_dedup} duplicates")
    print(f"  Unique examples: {after_dedup}")

    # Limit if requested
    if args.max_examples and len(all_examples) > args.max_examples:
        print(f"\nLimiting to {args.max_examples} examples")
        random.shuffle(all_examples)
        all_examples = all_examples[:args.max_examples]

    # Split
    print("\nCreating splits...")
    splits = stratified_split(
        all_examples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )

    # Create and save dataset
    raft_dataset = DatasetDict({
        'train': Dataset.from_list(splits['train']),
        'validation': Dataset.from_list(splits['validation']),
        'test': Dataset.from_list(splits['test'])
    })

    raft_dataset.save_to_disk(str(output_path))

    # Print statistics
    print("\n" + "=" * 70)
    print("Dataset Statistics")
    print("=" * 70)

    print("\nSource contributions:")
    for source, count in sorted(source_stats.items(), key=lambda x: -x[1]):
        print(f"  {source}: {count}")

    print("\nSplit sizes:")
    for split_name, split_data in raft_dataset.items():
        with_oracle = sum(1 for ex in split_data if ex.get('has_oracle', True))
        without_oracle = len(split_data) - with_oracle
        print(f"  {split_name}: {len(split_data)} total")
        print(f"    - With oracle: {with_oracle} ({100*with_oracle/len(split_data):.1f}%)")
        print(f"    - Without oracle: {without_oracle} ({100*without_oracle/len(split_data):.1f}%)")

    # Source distribution in train
    print("\nSource distribution in training set:")
    train_sources = {}
    for ex in splits['train']:
        src = ex.get('source', 'unknown')
        train_sources[src] = train_sources.get(src, 0) + 1

    for src, count in sorted(train_sources.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(splits['train'])
        print(f"  {src}: {count} ({pct:.1f}%)")

    # Save statistics
    stats = {
        "total_examples": len(all_examples),
        "train_size": len(splits['train']),
        "val_size": len(splits['validation']),
        "test_size": len(splits['test']),
        "source_stats": source_stats,
        "dedup_removed": before_dedup - after_dedup
    }

    stats_file = output_path / "dataset_stats.json"
    import json
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nSaved to: {output_path}")
    print(f"Statistics saved to: {stats_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
