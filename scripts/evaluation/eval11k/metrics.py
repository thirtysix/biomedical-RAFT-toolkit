"""Per-response metrics for the held-out RAFT evaluation (eval11k).

Frozen with PREREGISTRATION.md. Every rule here was set using validation-split targets
and the already-seen 20-question pilot outputs, before any eval11k generation existed.
Do not change a rule after reading eval11k outputs; add a new, clearly labelled
secondary metric instead.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- extraction
QUOTE_RE = re.compile(r"##begin_quote##\s*(.*?)\s*##end_quote##", re.S | re.I)
# Bracketed citations as the system prompt asks: [D1], [D1, D3], [D1; D2], [D1][D2]
CITE_BLOCK_RE = re.compile(r"\[\s*(D\d+(?:\s*[,;]\s*D\d+)*)\s*\]")
DOC_ID_RE = re.compile(r"D\d+")
# Any mention of a document id, bracketed or not (secondary metric only)
BARE_ID_RE = re.compile(r"\bD\d+\b")

# ---------------------------------------------------------------- IDK detector
# Applied to the response with RAFT quote spans removed, so a quoted sentence from a
# paper ("we cannot determine...") does not count as the model abstaining.
_SUBJ = r"(?:i|we|one)"
_CANNOT = r"(?:cannot|can\s*not|can't|am unable to|are unable to|am not able to|are not able to|is not possible to|unable to)"
_ADV = r"(?:\s+(?:definitively|directly|conclusively|fully|reliably|accurately|confidently|clearly|definitely))?"
_VERB = r"(?:answer|determine|conclude|confirm|say|establish|tell|provide an answer|provide a (?:definitive|direct|conclusive) answer)"
IDK_PATTERNS = [
    # "I cannot definitively answer", "we cannot conclusively determine"
    rf"\b{_SUBJ}\s+{_CANNOT}{_ADV}\s+{_VERB}\b",
    # "it is not possible to answer/determine"
    rf"\bit\s+is\s+(?:not\s+possible|impossible)\s+to{_ADV}\s+{_VERB}\b",
    # "this question cannot be (definitively) answered"
    rf"\bcannot\s+be{_ADV}\s+(?:answered|determined|concluded)\b",
    # "do not contain sufficient/enough information", "does not provide enough detail"
    r"\b(?:do|does|did)\s*(?:not|n't)\s+(?:contain|provide|include|offer|have)\s+(?:sufficient|enough|adequate|any|the)\s+(?:specific\s+|relevant\s+|direct\s+)?(?:information|details|evidence|data)\b",
    r"\b(?:insufficient|not enough)\s+(?:information|details|evidence|data)\b",
    # "none of the (provided) documents/them ... address/answer/contain"
    r"\bnone\s+of\s+(?:the|these|them|those)\b[^.\n]{0,120}?\b(?:address|addresses|answer|answers|contain|contains|discuss|mention|provide|provides|specifically|directly)\b",
    # NOT used: "documents ... do not directly answer". Oracle targets end with
    # "Note: Documents D3, D4 ... do not directly answer the specific question", which
    # describes the distractors, not an abstention (1.9% of validation targets).
]
IDK_RE = re.compile("|".join(f"(?:{p})" for p in IDK_PATTERNS), re.I)

# ---------------------------------------------------------------- non-English
# Scripts a biomedical English answer should not contain. Greek is deliberately
# excluded (alpha, beta, kappa...). A character counts only if it does not appear
# anywhere in the prompt, so names or symbols copied from a document are not flagged.
FOREIGN_RANGES = [
    (0x0400, 0x052F),  # Cyrillic
    (0x0590, 0x05FF),  # Hebrew
    (0x0600, 0x06FF),  # Arabic
    (0x0900, 0x097F),  # Devanagari
    (0x0E00, 0x0E7F),  # Thai
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3400, 0x4DBF),  # CJK ext A
    (0x4E00, 0x9FFF),  # CJK unified
    (0xAC00, 0xD7AF),  # Hangul
]


def _is_foreign(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in FOREIGN_RANGES)


# ---------------------------------------------------------------- normalisation
_PUNCT_EDGE = " \t\n\"'“”‘’`.,;:()[]…-"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = re.sub(r"\s+", " ", s)
    return s.strip(_PUNCT_EDGE)


def strip_quotes(text: str) -> str:
    return QUOTE_RE.sub(" ", text)


def is_idk(text: str) -> bool:
    return bool(IDK_RE.search(strip_quotes(text)))


def cited_ids(text: str) -> list[str]:
    """Bracketed citations in order of appearance (with repeats), outside quote spans."""
    out = []
    for block in CITE_BLOCK_RE.findall(strip_quotes(text)):
        out.extend(DOC_ID_RE.findall(block))
    return out


def quote_verified(quote: str, doc_texts: list[str], fuzzy: bool = False) -> bool:
    """Exact rule: after normalisation the quote (or, if it contains an ellipsis, every
    fragment of at least 10 characters) is a substring of one single document.
    Fuzzy rule (secondary): rapidfuzz partial_ratio >= 90 against one document."""
    q = norm(quote)
    if not q:
        return False
    docs = [norm(d) for d in doc_texts]
    if fuzzy:
        from rapidfuzz import fuzz
        return any(fuzz.partial_ratio(q, d) >= 90 for d in docs)
    frags = [norm(f) for f in re.split(r"\.\.\.|…|\[\.\.\.\]", q)]
    frags = [f for f in frags if len(f) >= 10] or [q]
    return any(all(f in d for f in frags) for d in docs)


def score_response(resp: str, row: dict, finish_reason: str | None = None) -> dict:
    """row: a test-split record with documents, oracle_ids, has_oracle, answer, messages."""
    doc_ids = [d["id"] for d in row["documents"]]
    doc_text = {d["id"]: d["text"] for d in row["documents"]}
    oracle = set(row["oracle_ids"])
    prompt_text = " ".join(m["content"] for m in row["messages"][:-1])

    quotes = QUOTE_RE.findall(resp)
    q_exact = [quote_verified(q, list(doc_text.values())) for q in quotes]
    q_fuzzy = [quote_verified(q, list(doc_text.values()), fuzzy=True) for q in quotes]
    q_from_oracle = [quote_verified(q, [doc_text[o] for o in oracle]) for q in quotes] if oracle else []

    cites = cited_ids(resp)
    cite_set = set(cites)
    valid = [c for c in cites if c in doc_text]
    idk = is_idk(resp)
    foreign = sorted({ch for ch in resp if _is_foreign(ch) and ch not in prompt_text})

    has_oracle = bool(row["has_oracle"])
    cites_oracle = bool(cite_set & oracle)
    if has_oracle:
        correct = (not idk) and cites_oracle
    else:
        correct = idk

    return {
        "has_oracle": has_oracle,
        "source": row["source"],
        "response_chars": len(resp),
        "truncated": finish_reason == "length",
        "idk": idk,
        "n_quotes": len(quotes),
        "n_quotes_exact": sum(q_exact),
        "n_quotes_fuzzy": sum(q_fuzzy),
        "has_quote": len(quotes) > 0,
        "quote_from_oracle": any(q_from_oracle),
        "n_cites": len(cites),
        "n_cites_valid": len(valid),
        "has_citation": len(cites) > 0,
        "cites_oracle": cites_oracle,
        "cites_distractor": bool(cite_set & (set(doc_ids) - oracle)),
        "any_id_mention": bool(BARE_ID_RE.search(resp)),
        "non_english": len(foreign) > 0,
        "foreign_chars": "".join(foreign[:20]),
        "quote_then_idk": len(quotes) > 0 and idk,
        "correct_behaviour": correct,
    }
