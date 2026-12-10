#!/usr/bin/env python3
"""
Convert BioASQ to RAFT format.

Similar to PubMedQA conversion but adapted for BioASQ's structure:
- Multiple question types (yesno, factoid, list, summary)
- Rich snippet context
- Expert-written ideal answers
"""

import argparse
import json
import random
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional

from datasets import Dataset, DatasetDict
from tqdm import tqdm

# Reuse retriever from convert_pubmedqa_to_raft
import sys
sys.path.insert(0, str(Path(__file__).parent))

# Import with renamed module (02_ prefix)
from importlib import util
spec = util.spec_from_file_location("convert_pubmedqa", Path(__file__).parent / "02_convert_pubmedqa_to_raft.py")
convert_pubmedqa = util.module_from_spec(spec)
spec.loader.exec_module(convert_pubmedqa)
DistractorRetriever = convert_pubmedqa.DistractorRetriever
format_as_chat_messages = convert_pubmedqa.format_as_chat_messages
from raft_layout import num_distractors as num_distractors_for, shuffle_and_label  # noqa: E402
from raft_targets import TARGET_VERSION, best_ideal_answer, bioasq_oracle_target, no_oracle_target  # noqa: E402


def generate_bioasq_raft_answer(*args, **kwargs):
    """Removed 2026-12-03 (truncated quotes with "...", answer after the quote, ended on
    "do not directly answer"). Targets now come from raft_targets.py."""
    raise RuntimeError("v1/v2 target builder removed; use raft_targets.bioasq_oracle_target")


def convert_bioasq_example(
    example: Dict,
    retriever: DistractorRetriever,
    num_distractors: int = 4,
    oracle_prob: float = 0.8
) -> Dict:
    """
    Convert a BioASQ example to RAFT format.

    Args:
        example: BioASQ example dict
        retriever: Distractor retriever
        num_distractors: Number of distractor documents
        oracle_prob: Probability of including oracle

    Returns:
        RAFT-formatted example
    """
    question = example["question"]
    contexts = example["contexts"]
    long_answer = example["long_answer"]
    question_type = example.get("type", "summary")

    # Combine contexts as oracle
    oracle_text = " ".join(contexts)

    # Decide if oracle is included
    include_oracle = random.random() < oracle_prob

    # v4: document count independent of include_oracle (num_distractors is ignored)
    n_distractors = num_distractors_for(include_oracle)

    # Retrieve distractors
    distractors = retriever.retrieve(
        query=question,
        oracle_text=oracle_text,
        num_distractors=n_distractors
    )

    # Build document list
    documents = []
    oracle_ids = []
    distractor_ids = []
    current_id = 1

    if include_oracle:
        oracle_id = f"D{current_id}"
        oracle_ids.append(oracle_id)
        documents.append({
            "id": oracle_id,
            "text": oracle_text,
            "is_oracle": True
        })
        current_id += 1

    for dist in distractors:
        dist_id = f"D{current_id}"
        distractor_ids.append(dist_id)
        documents.append({
            "id": dist_id,
            "text": dist.get("text", ""),
            "is_oracle": False
        })
        current_id += 1

    # v4: shuffle, then label D1..Dn in list order (v1-v3 kept the pre-shuffle
    # labels, so the oracle was always D1)
    shuffle_and_label(documents)

    oracle_ids = [d["id"] for d in documents if d["is_oracle"]]
    distractor_ids = [d["id"] for d in documents if not d["is_oracle"]]

    # Generate answer (v3)
    if include_oracle:
        answer = bioasq_oracle_target(
            question=question,
            question_type=question_type,
            exact_answer=example.get("answer", "") if isinstance(example.get("answer"), str) else "",
            ideal_answer=best_ideal_answer(example.get("ideal_answers") or [long_answer]),
            contexts=contexts,
            oracle_id=oracle_ids[0],
        )
    else:
        answer = no_oracle_target(distractor_ids)

    return {
        "question": question,
        "documents": documents,
        "oracle_ids": oracle_ids,
        "answer": answer,
        "source": "bioasq",
        "mesh_terms": [],
        "has_oracle": include_oracle,
        "question_type": question_type,
        "original_answer": long_answer,
        "final_decision": example.get("answer", "").lower() if question_type == "yesno" else "",
        "target_version": TARGET_VERSION,
    }


# Global retriever for multiprocessing workers
_worker_retriever = None
_worker_config = None


def _init_worker(index_path: str, num_distractors: int, oracle_prob: float, seed: int):
    """Initialize worker process by loading pre-built index."""
    global _worker_retriever, _worker_config

    # Each worker gets a unique seed based on process ID
    worker_seed = seed + mp.current_process()._identity[0] if mp.current_process()._identity else seed
    random.seed(worker_seed)

    # Load pre-built retriever (fast - just loads from disk)
    _worker_retriever = DistractorRetriever(index_path=index_path, quiet=True)
    _worker_config = {
        "num_distractors": num_distractors,
        "oracle_prob": oracle_prob
    }


def _convert_single_example(example: Dict) -> Optional[Dict]:
    """Convert a single example using the worker's retriever."""
    global _worker_retriever, _worker_config

    try:
        raft_example = convert_bioasq_example(
            example=example,
            retriever=_worker_retriever,
            num_distractors=_worker_config["num_distractors"],
            oracle_prob=_worker_config["oracle_prob"]
        )

        # Format as chat messages
        raft_example["messages"] = format_as_chat_messages(raft_example)

        return raft_example

    except Exception as e:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Convert BioASQ to RAFT format"
    )

    parser.add_argument(
        "--input_file",
        type=str,
        default="./data/raw/bioasq/bioasq_processed.json",
        help="Path to processed BioASQ JSON"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/processed/raft_training_bioasq",
        help="Directory to save RAFT dataset"
    )

    parser.add_argument(
        "--distractor_index",
        type=str,
        default="./data/distractor_index",
        help="Path to distractor retrieval index"
    )

    parser.add_argument(
        "--num_distractors",
        type=int,
        default=4,
        help="Number of distractor documents"
    )

    parser.add_argument(
        "--oracle_ratio",
        type=float,
        default=0.8,
        help="Ratio of examples with oracle"
    )

    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Ratio for training split"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)"
    )

    args = parser.parse_args()
    random.seed(args.seed)

    input_path = Path(args.input_file)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        print("Run 03_download_bioasq.py first to process BioASQ data")
        return

    print("=" * 70)
    print("Converting BioASQ to RAFT Format")
    print("=" * 70)
    if args.num_workers > 1:
        print(f"Parallel processing enabled: {args.num_workers} workers")

    # Load data
    with open(input_path, "r") as f:
        examples = json.load(f)

    print(f"Loaded {len(examples)} examples")

    # Initialize retriever (will load pre-built bm25s index if available)
    retriever = DistractorRetriever(index_path=args.distractor_index)

    # If no index, use within-dataset retrieval
    if not retriever.documents:
        print("Building index from BioASQ contexts...")
        docs = []
        for ex in examples:
            for ctx in ex.get("contexts", []):
                docs.append({"text": ctx})
        retriever = DistractorRetriever(documents=docs)

    # Convert examples
    if args.num_workers > 1:
        # Parallel processing - workers load pre-built index from disk
        print(f"Using {args.num_workers} workers...")
        with mp.Pool(
            processes=args.num_workers,
            initializer=_init_worker,
            initargs=(args.distractor_index, args.num_distractors, args.oracle_ratio, args.seed)
        ) as pool:
            converted = []
            with tqdm(total=len(examples), desc="Converting") as pbar:
                for result in pool.imap(_convert_single_example, examples, chunksize=50):
                    if result is not None:
                        converted.append(result)
                    pbar.update(1)
    else:
        # Single-threaded processing
        converted = []
        for example in tqdm(examples, desc="Converting"):
            try:
                raft_example = convert_bioasq_example(
                    example=example,
                    retriever=retriever,
                    num_distractors=args.num_distractors,
                    oracle_prob=args.oracle_ratio
                )
                raft_example["messages"] = format_as_chat_messages(raft_example)
                converted.append(raft_example)
            except Exception as e:
                print(f"Error: {e}")
                continue

    # Split into train/validation
    random.shuffle(converted)
    split_idx = int(len(converted) * args.train_ratio)
    train_examples = converted[:split_idx]
    val_examples = converted[split_idx:]

    # Create dataset
    raft_dataset = DatasetDict({
        "train": Dataset.from_list(train_examples),
        "validation": Dataset.from_list(val_examples)
    })

    raft_dataset.save_to_disk(str(output_path))

    # Calculate statistics
    train_oracle = sum(1 for ex in train_examples if ex["has_oracle"])
    val_oracle = sum(1 for ex in val_examples if ex["has_oracle"])

    print("\n" + "=" * 70)
    print("Conversion Complete")
    print("=" * 70)
    print(f"Train: {len(train_examples)} examples")
    print(f"  With oracle: {train_oracle} ({100*train_oracle/len(train_examples):.1f}%)")
    print(f"  Without oracle: {len(train_examples) - train_oracle} ({100*(len(train_examples)-train_oracle)/len(train_examples):.1f}%)")
    print(f"Validation: {len(val_examples)} examples")
    print(f"  With oracle: {val_oracle} ({100*val_oracle/len(val_examples):.1f}%)")
    print(f"  Without oracle: {len(val_examples) - val_oracle} ({100*(len(val_examples)-val_oracle)/len(val_examples):.1f}%)")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
