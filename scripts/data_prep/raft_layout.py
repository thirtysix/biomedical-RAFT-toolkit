"""Document layout for RAFT rows (v4, 2026-12-09).

v1-v3 assigned D1..Dn before shuffling and never reassigned them, so the oracle was
always D1; and every row had 4 distractors, so oracle rows had 5 documents and no-oracle
rows 4. Both gave has_oracle and the oracle away (leak test, commit 641bc38). Here the
document count is drawn independently of has_oracle and labels follow list order after
the shuffle.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional

DOC_COUNT_RANGE = (3, 6)


def num_distractors(include_oracle: bool, rng: Optional[random.Random] = None) -> int:
    """Draw the row's document count uniformly from DOC_COUNT_RANGE, independent of
    include_oracle, and return how many distractors that leaves."""
    rng = rng or random
    return rng.randint(*DOC_COUNT_RANGE) - int(include_oracle)


def shuffle_and_label(documents: List[Dict], rng: Optional[random.Random] = None) -> List[Dict]:
    """Shuffle in place, then label D1..Dn in list order. Returns the list."""
    rng = rng or random
    rng.shuffle(documents)
    for j, d in enumerate(documents, 1):
        d["id"] = f"D{j}"
    return documents
