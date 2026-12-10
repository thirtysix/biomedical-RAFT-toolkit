#!/usr/bin/env python3
"""
Build BM25 index for distractor retrieval.

This script creates a searchable index over PubMed abstracts that can be used
to find relevant-but-different documents as distractors for RAFT training.
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List

from datasets import load_from_disk
from tqdm import tqdm

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    print("Warning: rank_bm25 not installed. Install with: pip install rank_bm25")


def tokenize(text: str) -> List[str]:
    """
    Simple tokenization for BM25.

    Args:
        text: Input text

    Returns:
        List of tokens
    """
    # Basic preprocessing
    text = text.lower()
    # Keep alphanumeric and spaces
    tokens = []
    current_token = []

    for char in text:
        if char.isalnum():
            current_token.append(char)
        else:
            if current_token:
                tokens.append(''.join(current_token))
                current_token = []

    if current_token:
        tokens.append(''.join(current_token))

    # Filter short tokens
    return [t for t in tokens if len(t) > 2]


def build_index(
    source_path: str,
    output_path: str,
    max_documents: int = None,
    text_field: str = "text"
):
    """
    Build BM25 index from source documents.

    Args:
        source_path: Path to source dataset
        output_path: Path to save index
        max_documents: Maximum documents to index
        text_field: Field containing document text
    """
    if not BM25_AVAILABLE:
        print("Error: rank_bm25 is required. Install with: pip install rank_bm25")
        return

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Building Distractor Retrieval Index")
    print("=" * 70)

    # Load source data
    print(f"\nLoading source data from: {source_path}")
    source_path = Path(source_path)

    documents = []

    if source_path.is_dir():
        # HuggingFace dataset format
        try:
            dataset = load_from_disk(str(source_path))
            for split_name, split_data in dataset.items():
                print(f"  Loading {split_name}: {len(split_data)} examples")
                for ex in split_data:
                    text = ex.get(text_field, "")
                    if len(text) > 100:  # Filter very short texts
                        doc = {
                            "text": text,
                            "mesh_terms": ex.get("mesh_terms", ex.get("MESHES", []))
                        }
                        documents.append(doc)

                        if max_documents and len(documents) >= max_documents:
                            break

                if max_documents and len(documents) >= max_documents:
                    break

        except Exception as e:
            print(f"Error loading dataset: {e}")
            return

    elif source_path.suffix == ".json":
        # JSON file
        with open(source_path, "r") as f:
            data = json.load(f)

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    text = item.get(text_field, item.get("abstract", ""))
                else:
                    text = str(item)

                if len(text) > 100:
                    documents.append({"text": text, "mesh_terms": item.get("mesh_terms", [])})

                if max_documents and len(documents) >= max_documents:
                    break

    elif source_path.suffix == ".jsonl":
        # JSONL file
        with open(source_path, "r") as f:
            for line in f:
                item = json.loads(line)
                text = item.get(text_field, item.get("abstract", ""))
                if len(text) > 100:
                    documents.append({"text": text, "mesh_terms": item.get("mesh_terms", [])})

                if max_documents and len(documents) >= max_documents:
                    break

    print(f"\nTotal documents loaded: {len(documents)}")

    if not documents:
        print("No documents found!")
        return

    # Tokenize documents
    print("\nTokenizing documents...")
    tokenized_docs = []
    for doc in tqdm(documents, desc="Tokenizing"):
        tokens = tokenize(doc["text"])
        tokenized_docs.append(tokens)

    # Build BM25 index
    print("\nBuilding BM25 index...")
    bm25 = BM25Okapi(tokenized_docs)

    # Save documents
    print("\nSaving index...")
    docs_file = output_path / "documents.json"
    with open(docs_file, "w") as f:
        json.dump(documents, f)

    # Save BM25 index
    bm25_file = output_path / "bm25_index.pkl"
    with open(bm25_file, "wb") as f:
        pickle.dump(bm25, f)

    # Save metadata
    metadata = {
        "num_documents": len(documents),
        "source": str(source_path),
        "text_field": text_field
    }
    meta_file = output_path / "metadata.json"
    with open(meta_file, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 70)
    print("Index Built Successfully")
    print("=" * 70)
    print(f"Documents indexed: {len(documents)}")
    print(f"Output directory: {output_path}")
    print(f"Files created:")
    print(f"  - documents.json ({docs_file.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  - bm25_index.pkl ({bm25_file.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  - metadata.json")

    # Test retrieval
    print("\n" + "=" * 70)
    print("Testing Index")
    print("=" * 70)

    test_query = "diabetes treatment metformin glucose"
    query_tokens = tokenize(test_query)
    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]

    print(f"\nTest query: '{test_query}'")
    print("\nTop 3 results:")
    for i, idx in enumerate(top_indices, 1):
        text = documents[idx]["text"][:200] + "..."
        print(f"\n{i}. Score: {scores[idx]:.2f}")
        print(f"   {text}")


def main():
    parser = argparse.ArgumentParser(
        description="Build BM25 index for distractor retrieval"
    )

    parser.add_argument(
        "--source_data",
        type=str,
        default="../pubmed_finetune/data/processed/phase1",
        help="Path to source PubMed abstracts (dataset directory or JSON/JSONL file)"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/distractor_index",
        help="Directory to save index"
    )

    parser.add_argument(
        "--max_documents",
        type=int,
        default=None,
        help="Maximum documents to index (for testing or memory limits)"
    )

    parser.add_argument(
        "--text_field",
        type=str,
        default="text",
        help="Field containing document text"
    )

    args = parser.parse_args()

    build_index(
        source_path=args.source_data,
        output_path=args.output_dir,
        max_documents=args.max_documents,
        text_field=args.text_field
    )


if __name__ == "__main__":
    main()
