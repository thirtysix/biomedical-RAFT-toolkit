"""RAFT training targets (v3, 2026-12-03).

The v1/v2 targets never answered the question: a PubMedQA oracle target was one quoted
sentence (picked by word overlap with the authors' conclusion, which PubMedQA strips from
the context, so usually a methods or objective sentence) followed by "Note: Documents ...
do not directly address the specific question". Oracle and no-oracle targets both ended
on "the documents don't address this", and the fine-tunes learned to abstain (false IDK
62% for v2 against 4% for the untuned base, eval11k).

v3 targets:
  oracle present  -> state the answer first (Yes / No / mixed evidence for PubMedQA and
                     BioASQ yes/no; the expert ideal answer for other BioASQ types), cite
                     the oracle, then 1-2 verbatim quotes from it, RESULTS sentences
                     preferred. No sentence about the distractors.
  oracle absent   -> one short abstention that cites nothing.

Every quote is a substring of the oracle document text by construction; check_target()
verifies it.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

TARGET_VERSION = "v3"

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOP = set(
    """a an the and or but if of in on at to for from by with without as is are was were be been
    being this that these those it its their there which who whom whose what when where why how
    than then so such not no nor do does did done has have had having can could may might must
    shall should will would we our us you your they them he she his her i me my also more most
    less least very both each either neither all any some other into over under between among
    during after before about against within upon via per vs versus whether""".split()
)

# Section labels in PubMedQA contexts, in the order we prefer to quote from.
_LABEL_RANK = {"RESULTS": 0, "FINDINGS": 0, "CONCLUSIONS": 0, "METHODS": 2,
               "BACKGROUND": 3, "OBJECTIVE": 3, "OBJECTIVES": 3, "PURPOSE": 3, "AIMS": 3}

_DECISION_OPENERS = {
    "yes": "Yes. The findings in [{oid}] support this.",
    "no": "No. The findings in [{oid}] do not support this.",
    "maybe": "The evidence is mixed. The findings in [{oid}] neither clearly support nor rule this out.",
}


def _content_words(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def select_quotes(
    contexts: Sequence[str],
    labels: Optional[Sequence[str]],
    reference: str,
    max_quotes: int = 2,
    min_chars: int = 40,
    max_chars: int = 400,
) -> List[str]:
    """Pick up to max_quotes sentences from the contexts that best support `reference`
    (conclusion + question). RESULTS sentences rank first; within a section, more
    content-word overlap ranks first. The second quote must come from a preferred
    section and overlap at least half as much as the first."""
    ref = _content_words(reference)
    cands = []
    for i, ctx in enumerate(contexts):
        label = (labels[i] if labels and i < len(labels) else "") or ""
        rank = _LABEL_RANK.get(label.upper().split("/")[0], 1)
        for j, sent in enumerate(split_sentences(ctx)):
            if not (min_chars <= len(sent) <= max_chars):
                continue
            overlap = len(_content_words(sent) & ref)
            cands.append((rank, -overlap, i, j, sent, overlap))
    if not cands:
        # No sentence in the length window: quote the one with most overlap regardless.
        sents = [s for ctx in contexts for s in split_sentences(ctx)]
        if not sents:
            return []
        return [max(sents, key=lambda s: (len(_content_words(s) & ref), -len(s)))]
    cands.sort()
    best = cands[0]
    out = [best[4]]
    for c in cands[1:]:
        if len(out) >= max_quotes:
            break
        if c[0] <= 1 and c[5] >= max(2, best[5] // 2) and c[4] != best[4]:
            out.append(c[4])
    # Keep document order so the quotes read naturally.
    order = {c[4]: (c[2], c[3]) for c in cands}
    return sorted(out, key=lambda s: order[s])


def _quote_block(quotes: Sequence[str], oracle_id: str) -> str:
    return "\n".join(f"##begin_quote## {q} ##end_quote## [{oracle_id}]" for q in quotes)


def first_sentence(text: str) -> str:
    sents = split_sentences(text)
    return sents[0] if sents else text.strip()


def pubmedqa_oracle_target(
    question: str,
    final_decision: str,
    long_answer: str,
    contexts: Sequence[str],
    labels: Optional[Sequence[str]],
    oracle_id: str,
    with_conclusion: bool = False,
) -> str:
    decision = (final_decision or "").strip().lower()
    if decision not in _DECISION_OPENERS:
        raise ValueError(f"unknown final_decision {final_decision!r}")
    parts = [_DECISION_OPENERS[decision].format(oid=oracle_id)]
    if with_conclusion and long_answer:
        parts[0] += f" {first_sentence(long_answer)}"
    quotes = select_quotes(contexts, labels, f"{long_answer} {question}")
    if quotes:
        parts.append(_quote_block(quotes, oracle_id))
    return "\n\n".join(parts)


_LEADING_YESNO = re.compile(r"^\s*(?:yes|no)\b[\s,.;:-]*", re.I)
_GLUED = re.compile(r"[a-z]{3}[A-Z][a-z]{2,}")  # "in vitroMost": snippets pasted without spaces


def best_ideal_answer(ideal_answers: Sequence[str], max_chars: int = 600) -> str:
    """BioASQ gives several ideal answers; some are snippets glued together. Prefer the
    shortest one (>= 20 chars) without glued sentences; trim to whole sentences."""
    cands = [a.strip() for a in ideal_answers if a and len(a.strip()) >= 20]
    if not cands:
        return (ideal_answers[0] if ideal_answers else "").strip()
    clean = [a for a in cands if not _GLUED.search(a)] or cands
    best = min(clean, key=len)
    if len(best) > max_chars:
        out = ""
        for sent in split_sentences(best):
            if out and len(out) + len(sent) + 1 > max_chars:
                break
            out = f"{out} {sent}".strip()
        best = out
    return best


def bioasq_oracle_target(
    question: str,
    question_type: str,
    exact_answer: str,
    ideal_answer: str,
    contexts: Sequence[str],
    oracle_id: str,
) -> str:
    """BioASQ snippets carry no section labels; the ideal answer is expert-written from
    them, so it is used as the answer text. Factoid exact answers from 03 are unreliable
    (single characters), so only yes/no exact answers are used."""
    ideal = (ideal_answer or "").strip()
    if question_type == "yesno" and exact_answer.strip().lower() in ("yes", "no"):
        word = exact_answer.strip().capitalize()
        rest = _LEADING_YESNO.sub("", ideal)
        rest = rest[:1].upper() + rest[1:] if rest else ""
        head = f"{word}. {rest} [{oracle_id}]" if rest else f"{word}. [{oracle_id}]"
    else:
        head = f"{ideal} [{oracle_id}]"
    quotes = select_quotes(contexts, None, f"{ideal} {question}", max_quotes=1)
    return f"{head}\n\n{_quote_block(quotes, oracle_id)}" if quotes else head


def no_oracle_target(doc_ids: Sequence[str]) -> str:
    ids = ", ".join(sorted(doc_ids, key=lambda d: int(d[1:])))
    return (
        "I cannot answer this question from the provided documents. "
        f"They ({ids}) discuss related topics, but none of them addresses this question."
    )


_QUOTE_RE = re.compile(r"##begin_quote##\s*(.*?)\s*##end_quote##", re.S)
_BANNED = ("do not directly address", "do not directly answer")


def check_target(answer: str, has_oracle: bool, oracle_text: Optional[str],
                 final_decision: Optional[str] = None) -> List[str]:
    """Return a list of problems (empty = fine)."""
    problems = []
    low = answer.lower()
    for b in _BANNED:
        if b in low:
            problems.append(f"banned phrase: {b}")
    if has_oracle:
        for q in _QUOTE_RE.findall(answer):
            if oracle_text is None or q not in oracle_text:
                problems.append("quote not verbatim in oracle")
        if final_decision in ("yes", "no") and not answer.startswith(final_decision.capitalize() + "."):
            problems.append("decision not stated first")
        if final_decision == "maybe" and not answer.startswith("The evidence is mixed"):
            problems.append("maybe not stated first")
        if not re.search(r"\[D\d+\]", answer):
            problems.append("no citation")
    return problems
