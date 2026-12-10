#!/usr/bin/env python3
"""
Convert PubMedQA to RAFT (Retrieval-Augmented Fine-Tuning) format.

This script:
1. Loads PubMedQA data
2. Retrieves distractor documents for each example
3. Reformats answers with chain-of-thought and citations
4. Applies 80/20 oracle/no-oracle split
5. Saves in RAFT training format
"""

import argparse
import json
import random
import re
import sys
import multiprocessing as mp
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pickle

from datasets import Dataset, DatasetDict, load_from_disk
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from raft_layout import num_distractors as num_distractors_for, shuffle_and_label  # noqa: E402
from raft_targets import TARGET_VERSION, no_oracle_target, pubmedqa_oracle_target  # noqa: E402

# Import BM25 retriever - prefer bm25s (fast) over rank_bm25 (slow)
BM25S_AVAILABLE = False
BM25_AVAILABLE = False

try:
    import bm25s
    import Stemmer
    BM25S_AVAILABLE = True
except ImportError:
    try:
        from rank_bm25 import BM25Okapi
        BM25_AVAILABLE = True
        print("Warning: bm25s not installed, using slower rank_bm25. Install bm25s for ~1000x speedup.")
    except ImportError:
        print("Warning: No BM25 library installed. Distractor retrieval will use random fallback.")


class DistractorRetriever:
    """Retrieve distractor documents using BM25 (bm25s or rank_bm25)."""

    def __init__(self, index_path: str = None, documents: List[Dict] = None, quiet: bool = False):
        """
        Initialize retriever from saved index or documents.

        Args:
            index_path: Path to saved BM25 index
            documents: List of document dicts with 'text' and optionally 'mesh_terms'
            quiet: If True, suppress progress messages (for worker processes)
        """
        self.documents = []
        self.bm25 = None
        self.use_bm25s = BM25S_AVAILABLE
        self.stemmer = Stemmer.Stemmer("english") if BM25S_AVAILABLE else None
        self.quiet = quiet
        self.index_path = index_path

        if index_path and Path(index_path).exists():
            self._load_index(index_path)
        elif documents:
            self._build_index(documents)

    def _log(self, msg: str):
        """Print message if not in quiet mode."""
        if not self.quiet:
            print(msg)

    def _load_index(self, index_path: str):
        """Load pre-built BM25 index."""
        index_path = Path(index_path)

        # Load documents
        docs_path = index_path / "documents.json"
        if docs_path.exists():
            with open(docs_path, "r") as f:
                self.documents = json.load(f)

        self._log(f"Loaded {len(self.documents)} documents")

        # Try to load pre-built bm25s index first
        bm25s_index_path = index_path / "bm25s_index"
        if BM25S_AVAILABLE and bm25s_index_path.exists():
            self._log("Loading pre-built bm25s index...")
            self.bm25 = bm25s.BM25.load(str(bm25s_index_path), load_corpus=False)
            self.use_bm25s = True
            self._log(f"Loaded bm25s index")
        elif BM25S_AVAILABLE and self.documents:
            # Build and save for future use
            self._log("Building bm25s index (this is fast)...")
            self._build_bm25s_index()
            # Save for future runs
            self._save_bm25s_index(index_path)
        elif BM25_AVAILABLE:
            # Fall back to rank_bm25 pickle if exists
            bm25_path = index_path / "bm25_index.pkl"
            if bm25_path.exists():
                self._log("Loading rank_bm25 index (slow queries expected)...")
                with open(bm25_path, "rb") as f:
                    self.bm25 = pickle.load(f)
                self.use_bm25s = False

    def _build_index(self, documents: List[Dict]):
        """Build BM25 index from documents."""
        self.documents = documents

        if BM25S_AVAILABLE:
            self._build_bm25s_index()
        elif BM25_AVAILABLE:
            self._log("Building rank_bm25 index (slow)...")
            tokenized = [self._tokenize_simple(doc.get("text", "")) for doc in documents]
            self.bm25 = BM25Okapi(tokenized)
            self.use_bm25s = False
            self._log(f"Built rank_bm25 index with {len(documents)} documents")
        else:
            self._log("No BM25 library available, using random distractors")

    def _build_bm25s_index(self):
        """Build fast bm25s index."""
        texts = [doc.get("text", "") for doc in self.documents]
        corpus_tokens = bm25s.tokenize(texts, stemmer=self.stemmer, show_progress=False)
        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens, show_progress=False)
        self.use_bm25s = True
        self._log(f"Built bm25s index with {len(self.documents)} documents")

    def _save_bm25s_index(self, index_path: str):
        """Save bm25s index for faster loading."""
        if self.bm25 and self.use_bm25s:
            save_path = Path(index_path) / "bm25s_index"
            save_path.mkdir(parents=True, exist_ok=True)
            self.bm25.save(str(save_path))
            self._log(f"Saved bm25s index to {save_path}")

    def _tokenize_simple(self, text: str) -> List[str]:
        """Simple tokenization for rank_bm25."""
        return text.lower().split()

    def retrieve(
        self,
        query: str,
        oracle_text: str,
        num_distractors: int = 4,
        mesh_filter: List[str] = None
    ) -> List[Dict]:
        """
        Retrieve distractor documents.

        Args:
            query: Query text (usually the question)
            oracle_text: Text of the oracle document (to exclude similar)
            num_distractors: Number of distractors to retrieve
            mesh_filter: Optional MeSH terms to filter by

        Returns:
            List of distractor documents
        """
        if not self.documents:
            return []

        if self.bm25 is None:
            # Fallback: random selection
            candidates = [d for d in self.documents
                         if d.get("text", "")[:100] != oracle_text[:100]]
            return random.sample(candidates, min(num_distractors, len(candidates)))

        # Get top candidates
        top_k = min(num_distractors * 5, len(self.documents))

        if self.use_bm25s:
            # Fast bm25s retrieval
            query_tokens = bm25s.tokenize([query], stemmer=self.stemmer, show_progress=False)
            results, scores = self.bm25.retrieve(query_tokens, k=top_k)
            top_indices = results[0].tolist()
        else:
            # Slower rank_bm25 retrieval
            query_tokens = self._tokenize_simple(query)
            scores = self.bm25.get_scores(query_tokens)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        # Filter candidates
        distractors = []
        oracle_words = set(oracle_text.lower().split()[:50])

        for idx in top_indices:
            doc = self.documents[idx]
            doc_text = doc.get("text", "")

            # Skip if too similar to oracle (likely same document)
            doc_words = set(doc_text.lower().split()[:50])
            overlap = len(oracle_words & doc_words) / max(len(oracle_words), 1)
            if overlap > 0.7:
                continue

            # Optional MeSH filtering
            if mesh_filter:
                doc_mesh = doc.get("mesh_terms", [])
                if not any(m in doc_mesh for m in mesh_filter):
                    continue

            distractors.append(doc)
            if len(distractors) >= num_distractors:
                break

        return distractors


def format_document(doc_id: str, text: str, title: str = None, year: str = None) -> str:
    """
    Format a document for the RAFT prompt.

    Args:
        doc_id: Document identifier (D1, D2, etc.)
        text: Document content
        title: Optional title
        year: Optional publication year

    Returns:
        Formatted document string
    """
    header = f"[{doc_id}]"
    if title:
        header += f" {title}"
    if year:
        header += f" ({year})"

    return f"{header}\n{text}"


def generate_raft_answer(*args, **kwargs):
    """Removed 2026-12-03. The v1/v2 targets never stated an answer (one quoted, usually
    methods, sentence + "Note: Documents ... do not directly address the specific question")
    and the fine-tunes learned to abstain. Targets now come from raft_targets.py."""
    raise RuntimeError("v1/v2 target builder removed; use raft_targets.pubmedqa_oracle_target")


def extract_contexts_text(example: Dict) -> str:
    """
    Extract context text from PubMedQA example.

    Handles different data formats:
    - pqa_labeled: context is a dict with 'contexts' key containing list
    - pqa_artificial: CONTEXTS is a list

    Args:
        example: PubMedQA example dict

    Returns:
        Combined context text as string
    """
    # Try different field names
    contexts = example.get("CONTEXTS", example.get("context", None))

    if contexts is None:
        return ""

    # Handle nested dict structure (pqa_labeled format)
    if isinstance(contexts, dict):
        contexts = contexts.get("contexts", [])

    # Now contexts should be a list
    if isinstance(contexts, list):
        return " ".join(str(c) for c in contexts)

    # Fallback: treat as string
    return str(contexts)


def convert_pubmedqa_example(
    example: Dict,
    retriever: DistractorRetriever,
    doc_id_start: int = 1,
    num_distractors: int = 4,
    oracle_prob: float = 0.8
) -> Dict:
    """
    Convert a single PubMedQA example to RAFT format.

    Args:
        example: PubMedQA example dict
        retriever: Distractor retriever
        doc_id_start: Starting document ID number
        num_distractors: Number of distractor documents
        oracle_prob: Probability of including oracle document

    Returns:
        RAFT-formatted example
    """
    question = example.get("QUESTION", example.get("question", ""))
    long_answer = example.get("LONG_ANSWER", example.get("long_answer", ""))
    mesh_terms = example.get("MESHES", example.get("mesh_terms", []))

    # Extract context text (handles both pqa_labeled and pqa_artificial formats)
    oracle_text = extract_contexts_text(example)

    # Decide if oracle is included
    include_oracle = random.random() < oracle_prob

    # v4: document count independent of include_oracle (num_distractors is ignored)
    n_distractors = num_distractors_for(include_oracle)

    # Retrieve distractors
    distractors = retriever.retrieve(
        query=question,
        oracle_text=oracle_text,
        num_distractors=n_distractors,
        mesh_filter=mesh_terms[:3] if mesh_terms else None
    )

    # Build document list
    documents = []
    oracle_ids = []
    distractor_ids = []

    current_id = doc_id_start

    if include_oracle:
        # Add oracle document
        oracle_id = f"D{current_id}"
        oracle_ids.append(oracle_id)
        documents.append({
            "id": oracle_id,
            "text": oracle_text,
            "is_oracle": True
        })
        current_id += 1

    # Add distractor documents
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

    # Generate RAFT answer (v3: decision first, then verbatim RESULTS quotes)
    final_decision = example.get("final_decision", example.get("FINAL_DECISION", ""))
    if include_oracle:
        ctx = example.get("context") or {}
        answer = pubmedqa_oracle_target(
            question=question,
            final_decision=final_decision,
            long_answer=long_answer,
            contexts=list(ctx.get("contexts") or example.get("CONTEXTS") or [oracle_text]),
            labels=list(ctx.get("labels") or example.get("LABELS") or []),
            oracle_id=oracle_ids[0],
        )
    else:
        answer = no_oracle_target(distractor_ids)

    # Format for training
    return {
        "question": question,
        "documents": documents,
        "oracle_ids": oracle_ids,
        "answer": answer,
        "source": "pubmedqa",
        "mesh_terms": mesh_terms,
        "has_oracle": include_oracle,
        "original_answer": long_answer,
        "final_decision": final_decision,
        "target_version": TARGET_VERSION,
    }


def format_as_chat_messages(example: Dict, system_prompt: str = None) -> List[Dict]:
    """
    Format RAFT example as chat messages for training.

    Args:
        example: RAFT example dict
        system_prompt: Optional custom system prompt

    Returns:
        List of message dicts
    """
    if system_prompt is None:
        system_prompt = (
            "You are a biomedical research assistant. Answer questions based ONLY on "
            "the provided documents. Cite sources using document IDs like [D1], [D2], etc. "
            "Use ##begin_quote## and ##end_quote## to mark verbatim quotes from documents. "
            "If the documents don't contain enough information to answer the question, "
            "clearly state that."
        )

    # Build document context
    doc_texts = []
    for doc in example["documents"]:
        doc_texts.append(f"[{doc['id']}] {doc['text']}")

    documents_str = "\n\n".join(doc_texts)

    user_message = f"Documents:\n{documents_str}\n\nQuestion: {example['question']}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": example["answer"]}
    ]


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
        raft_example = convert_pubmedqa_example(
            example=example,
            retriever=_worker_retriever,
            num_distractors=_worker_config["num_distractors"],
            oracle_prob=_worker_config["oracle_prob"]
        )

        # Format as chat messages
        messages = format_as_chat_messages(raft_example)
        raft_example["messages"] = messages

        return raft_example

    except Exception as e:
        return None


def convert_dataset(
    input_path: str,
    output_path: str,
    retriever: DistractorRetriever,
    index_path: str,
    num_distractors: int = 4,
    oracle_prob: float = 0.8,
    max_examples: int = None,
    num_workers: int = 1,
    seed: int = 42
):
    """
    Convert entire PubMedQA dataset to RAFT format.

    Args:
        input_path: Path to PubMedQA dataset
        output_path: Path to save RAFT dataset
        retriever: Distractor retriever
        index_path: Path to distractor index (for worker processes)
        num_distractors: Number of distractors per example
        oracle_prob: Probability of including oracle
        max_examples: Maximum examples to process (for testing)
        num_workers: Number of parallel workers (1 = single-threaded)
        seed: Random seed
    """
    print(f"\nConverting: {input_path}")
    dataset = load_from_disk(input_path)

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    converted_splits = {}

    for split_name, split_data in dataset.items():
        print(f"\nProcessing {split_name} split ({len(split_data)} examples)...")

        if max_examples:
            split_data = split_data.select(range(min(max_examples, len(split_data))))

        examples_list = list(split_data)

        if num_workers > 1:
            # Parallel processing
            print(f"Using {num_workers} workers...")

            # Initialize pool - workers load pre-built index from disk (fast)
            with mp.Pool(
                processes=num_workers,
                initializer=_init_worker,
                initargs=(index_path, num_distractors, oracle_prob, seed)
            ) as pool:
                # Process with progress bar
                converted_examples = []
                with tqdm(total=len(examples_list), desc=f"Converting {split_name}") as pbar:
                    for result in pool.imap(_convert_single_example, examples_list, chunksize=100):
                        if result is not None:
                            converted_examples.append(result)
                        pbar.update(1)
        else:
            # Single-threaded processing
            converted_examples = []
            for example in tqdm(examples_list, desc=f"Converting {split_name}"):
                try:
                    raft_example = convert_pubmedqa_example(
                        example=example,
                        retriever=retriever,
                        num_distractors=num_distractors,
                        oracle_prob=oracle_prob
                    )

                    # Format as chat messages
                    messages = format_as_chat_messages(raft_example)
                    raft_example["messages"] = messages

                    converted_examples.append(raft_example)

                except Exception as e:
                    print(f"Error converting example: {e}")
                    continue

        # Create dataset
        converted_splits[split_name] = Dataset.from_list(converted_examples)

    # Save
    raft_dataset = DatasetDict(converted_splits)
    raft_dataset.save_to_disk(str(output_path))

    # Print statistics
    print("\n" + "=" * 70)
    print("Conversion Statistics")
    print("=" * 70)

    for split_name, split_data in raft_dataset.items():
        has_oracle = sum(1 for ex in split_data if ex["has_oracle"])
        no_oracle = len(split_data) - has_oracle
        print(f"{split_name}:")
        print(f"  Total examples: {len(split_data)}")
        print(f"  With oracle: {has_oracle} ({100*has_oracle/len(split_data):.1f}%)")
        print(f"  Without oracle: {no_oracle} ({100*no_oracle/len(split_data):.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert PubMedQA to RAFT format"
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default="./data/raw/pubmedqa",
        help="Directory containing PubMedQA datasets"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/processed/raft_training",
        help="Directory to save RAFT datasets"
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
        help="Number of distractor documents per example"
    )

    parser.add_argument(
        "--oracle_ratio",
        type=float,
        default=0.8,
        help="Ratio of examples that include oracle document"
    )

    parser.add_argument(
        "--subsets",
        type=str,
        nargs="+",
        default=["pqa_labeled", "pqa_artificial"],
        help="PubMedQA subsets to convert"
    )

    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum examples per subset (for testing)"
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
        help="Number of parallel workers (default: 1, use more for faster processing)"
    )

    args = parser.parse_args()

    random.seed(args.seed)

    print("=" * 70)
    print("Converting PubMedQA to RAFT Format")
    print("=" * 70)
    if args.num_workers > 1:
        print(f"Parallel processing enabled: {args.num_workers} workers")

    # Initialize retriever
    print("\nInitializing distractor retriever...")
    retriever = DistractorRetriever(index_path=args.distractor_index)

    # If no index, build from existing PubMed data or use within-dataset retrieval
    if not retriever.documents:
        print("No distractor index found. Will use within-dataset retrieval.")
        # We'll build a simple index from the artificial dataset itself
        # This is a fallback - ideally you'd use the build_distractor_index.py first

    # Convert each subset
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)

    for subset in args.subsets:
        subset_input = input_path / subset
        if not subset_input.exists():
            print(f"Subset {subset} not found at {subset_input}, skipping...")
            continue

        subset_output = output_path / subset

        # For within-dataset retrieval, load documents from the dataset itself
        if not retriever.documents:
            print(f"Building temporary index from {subset}...")
            ds = load_from_disk(str(subset_input))
            docs = []
            for split_data in ds.values():
                for ex in split_data:
                    # Use the helper function to extract context text
                    text = extract_contexts_text(ex)
                    if text:  # Only add non-empty texts
                        docs.append({
                            "text": text,
                            "mesh_terms": ex.get("MESHES", ex.get("mesh_terms", []))
                        })
            retriever = DistractorRetriever(documents=docs)

        convert_dataset(
            input_path=str(subset_input),
            output_path=str(subset_output),
            retriever=retriever,
            index_path=args.distractor_index,
            num_distractors=args.num_distractors,
            oracle_prob=args.oracle_ratio,
            max_examples=args.max_examples,
            num_workers=args.num_workers,
            seed=args.seed
        )

    print("\n" + "=" * 70)
    print("Conversion complete!")
    print(f"Output saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
