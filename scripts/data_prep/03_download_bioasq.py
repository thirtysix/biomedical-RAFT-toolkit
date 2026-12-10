#!/usr/bin/env python3
"""
Download and prepare BioASQ dataset.

BioASQ requires registration at http://bioasq.org/
After registration, download the Task B (Question Answering) datasets.

This script processes the downloaded JSON files into a standardized format.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List


def process_bioasq_file(input_file: str) -> List[Dict]:
    """
    Process a BioASQ JSON file.

    Args:
        input_file: Path to BioASQ JSON file

    Returns:
        List of processed question-answer examples
    """
    with open(input_file, "r") as f:
        data = json.load(f)

    questions = data.get("questions", [])
    processed = []

    for q in questions:
        question_type = q.get("type", "")
        body = q.get("body", "")

        # Get relevant snippets
        snippets = q.get("snippets", [])
        contexts = []
        for snippet in snippets:
            text = snippet.get("text", "")
            if text:
                contexts.append(text)

        # Get answer based on type
        if question_type == "yesno":
            answer = q.get("exact_answer", "")
            long_answer = q.get("ideal_answer", [""])[0] if isinstance(q.get("ideal_answer"), list) else q.get("ideal_answer", "")
        elif question_type == "factoid":
            exact = q.get("exact_answer", [[]])
            # Factoid exact answers are a list of strings (sometimes nested lists); [0][0] on
            # a string kept only its first character.
            first = exact[0] if exact else ""
            answer = first[0] if isinstance(first, list) and first else (first if isinstance(first, str) else "")
            long_answer = q.get("ideal_answer", [""])[0] if isinstance(q.get("ideal_answer"), list) else q.get("ideal_answer", "")
        elif question_type == "list":
            exact = q.get("exact_answer", [[]])
            answer = ", ".join([item[0] for item in exact if item]) if exact else ""
            long_answer = q.get("ideal_answer", [""])[0] if isinstance(q.get("ideal_answer"), list) else q.get("ideal_answer", "")
        elif question_type == "summary":
            answer = ""
            long_answer = q.get("ideal_answer", [""])[0] if isinstance(q.get("ideal_answer"), list) else q.get("ideal_answer", "")
        else:
            continue

        if not contexts or not long_answer:
            continue

        processed.append({
            "question": body,
            "contexts": contexts,
            "answer": answer,
            "long_answer": long_answer,
            # Every ideal answer: [0] is sometimes snippets glued together (see raft_targets.best_ideal_answer)
            "ideal_answers": q["ideal_answer"] if isinstance(q.get("ideal_answer"), list) else [long_answer],
            "type": question_type,
            "source": "bioasq"
        })

    return processed


def main():
    parser = argparse.ArgumentParser(
        description="Process BioASQ dataset"
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing BioASQ JSON files"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/raw/bioasq",
        help="Directory to save processed data"
    )

    args = parser.parse_args()

    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Processing BioASQ Dataset")
    print("=" * 70)
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")

    # Find all JSON files
    json_files = list(input_path.glob("*.json"))
    if not json_files:
        print(f"\nNo JSON files found in {input_path}")
        print("\nTo use BioASQ:")
        print("1. Register at http://bioasq.org/")
        print("2. Download Task B (QA) datasets")
        print("3. Place JSON files in the input directory")
        print("4. Run this script again")
        return

    all_examples = []

    for json_file in json_files:
        print(f"\nProcessing: {json_file.name}")
        examples = process_bioasq_file(str(json_file))
        print(f"  Extracted {len(examples)} examples")
        all_examples.extend(examples)

    # Save combined data
    output_file = output_path / "bioasq_processed.json"
    with open(output_file, "w") as f:
        json.dump(all_examples, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Total examples: {len(all_examples)}")
    print(f"Saved to: {output_file}")

    # Statistics by type
    type_counts = {}
    for ex in all_examples:
        t = ex["type"]
        type_counts[t] = type_counts.get(t, 0) + 1

    print("\nBy question type:")
    for t, count in sorted(type_counts.items()):
        print(f"  {t}: {count}")

    print("=" * 70)


if __name__ == "__main__":
    main()
