#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the benchmark's passages from PubMed and render the prompts the reference models were given.

The dataset ships no abstract text. Each passage is a (pmid, chunk_index) with character offsets into the abstract
as rebuilt by `build_abstract()` below (and, for a few passages, a section label PubMed has since dropped), plus
the SHA-256 of the passage text. This script fetches the abstracts with
NCBI E-utilities (efetch), cuts the passages, and keeps only those whose hash matches. When PubMed has edited a
record since the snapshot, the passage is searched for anywhere in the abstract by its hash; if it is still not
found it is reported missing and its row is marked incomplete.

Standard library only. NCBI allows 3 requests a second without a key, 10 with one (env NCBI_API_KEY); about 25
requests fetch every abstract. Fetched XML is cached, so a rerun makes no requests.

  python rehydrate.py                      # data/ -> rehydrated/{passages.jsonl, prompts.jsonl, report.json}
  python rehydrate.py --cache efetch_cache --out rehydrated

Abstract text courtesy of the U.S. National Library of Medicine. Copyright in an abstract can rest with its
publisher; this dataset does not redistribute abstract text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH = 200

# Prompt B: the system prompt every reference arm was run with (models fine-tuned on their own format, such as v5,
# were run with their training prompt instead; see the dataset card).
SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Answer the yes/no research question using ONLY the provided documents.\n"
    "- Begin your answer with exactly one word: \"Yes.\", \"No.\" or \"Maybe.\" (use \"Maybe.\" only when the documents "
    "give mixed evidence).\n"
    "- Then explain in 2-4 sentences, citing documents by ID like [D1], [D2], and quoting the key finding verbatim "
    "between ##begin_quote## and ##end_quote##.\n"
    "- Base the decision on what the studies found (results, conclusions), not on their aims or background.\n"
    "- If no document contains a finding that answers the question, reply only: \"The documents do not contain "
    "enough information to answer this question.\"\n\n"
    "Example of the expected format:\n"
    "No. In the trial reported in [D2], ##begin_quote##mortality did not differ between the two groups "
    "(12% vs 13%, p=0.71)##end_quote##, so the intervention did not reduce mortality."
)


def build_abstract(article: ET.Element) -> str:
    """The abstract string the offsets index into: each AbstractText's text with whitespace runs collapsed, prefixed
    'Label: ' when it has a Label attribute, joined by single spaces."""
    parts = []
    for at in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
        t = re.sub(r"\s+", " ", "".join(at.itertext())).strip()
        label = at.get("Label")
        if t:
            parts.append(f"{label}: {t}" if label else t)
    return " ".join(parts)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_user(question: str, docs: list[tuple[str, str]]) -> str:
    """docs: [(doc_id, text)] in the order shown."""
    return "Documents:\n" + "\n\n".join(f"[{d}] {t}" for d, t in docs) + f"\n\nQuestion: {question}"


def fetch(pmids: list[str], cache: Path, tool: str = "pubmed_abstention_benchmark") -> dict[str, str]:
    """pmid -> rebuilt abstract ('' when PubMed returns the record without an abstract). Missing pmids are absent."""
    cache.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("NCBI_API_KEY")
    wait = 0.11 if key else 0.35
    out: dict[str, str] = {}
    pmids = sorted(set(pmids), key=int)
    for i in range(0, len(pmids), BATCH):
        ids = pmids[i:i + BATCH]
        f = cache / f"efetch_{sha(','.join(ids))[:16]}.xml"
        if not f.exists():
            data = {"db": "pubmed", "retmode": "xml", "id": ",".join(ids), "tool": tool}
            if key:
                data["api_key"] = key
            body = urllib.parse.urlencode(data).encode()
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(urllib.request.Request(EFETCH, data=body), timeout=120) as r:
                        f.write_bytes(r.read())
                    break
                except Exception as e:  # noqa: BLE001  (HTTP 429/5xx, timeouts: back off and retry)
                    if attempt == 4:
                        raise
                    print(f"  efetch retry {attempt + 1}: {e}", file=sys.stderr)
                    time.sleep(2 ** attempt * 2)
            time.sleep(wait)
        root = ET.parse(f).getroot()
        for art in root.findall("PubmedArticle"):
            out[art.findtext("./MedlineCitation/PMID")] = build_abstract(art)
        print(f"  {min(i + BATCH, len(pmids))} of {len(pmids)} pmids", file=sys.stderr)
    return out


def locate(abstract: str, start: int | None, length: int, digest: str, prefix: str = "") -> str | None:
    """The passage text if its hash matches at the given offset, or anywhere in the abstract at the same length.
    prefix: a section label the snapshot carried and PubMed has since dropped ("ABSTRACT: "); it is put back first."""
    n = length - len(prefix)
    if start is not None and sha(prefix + abstract[start:start + n]) == digest:
        return prefix + abstract[start:start + n]
    for s in range(0, len(abstract) - n + 1):
        if sha(prefix + abstract[s:s + n]) == digest:
            return prefix + abstract[s:s + n]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    ap.add_argument("--data", default=here / "data", type=Path)
    ap.add_argument("--cache", default=here / "efetch_cache", type=Path)
    ap.add_argument("--out", default=here / "rehydrated", type=Path)
    a = ap.parse_args()

    passages = [json.loads(l) for l in open(a.data / "passages.jsonl")]
    rows = [json.loads(l) for l in open(a.data / "questions.jsonl")]
    abstracts = fetch([p["pmid"] for p in passages], a.cache)

    text, status = {}, {"exact": 0, "shifted": 0, "missing": 0}
    for p in passages:
        k = (p["pmid"], p["chunk_index"])
        pre = p.get("prefix", "")
        t = locate(abstracts.get(p["pmid"], ""), p["start"], p["length"], p["sha256"], pre)
        if t is None:
            status["missing"] += 1
            continue
        at = p["start"] is not None and pre + abstracts[p["pmid"]][p["start"]:p["start"] + p["length"] - len(pre)] == t
        status["exact" if at else "shifted"] += 1
        text[k] = t

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "passages.jsonl", "w") as f:
        for p in passages:
            k = (p["pmid"], p["chunk_index"])
            if k in text:
                f.write(json.dumps({"pmid": p["pmid"], "chunk_index": p["chunk_index"], "text": text[k]}) + "\n")
    complete = 0
    with open(a.out / "prompts.jsonl", "w") as f:
        for r in rows:
            docs = [(d["doc_id"], text.get((d["pmid"], d["chunk_index"]))) for d in r["docs"]]
            ok = all(t is not None for _, t in docs)
            complete += ok
            rec = {"id": r["id"], "complete": ok}
            if ok:
                rec["messages"] = [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": render_user(r["question"], docs)}]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rep = {"passages": len(passages), **status, "rows": len(rows), "rows_complete": complete,
           "pmids_returned": len(abstracts), "pmids_requested": len({p["pmid"] for p in passages})}
    (a.out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
