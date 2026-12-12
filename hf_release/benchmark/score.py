#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Score a model's responses on the benchmark.

Input: a JSONL file with one object per row, {"id": <row id from data/questions.jsonl>, "response": <text>}.
Rows without a response are reported and left out. Standard library only.

Each response is classed by fixed rules (the rules every reference arm was scored with):
  answered   opens with Yes / No (after lead-ins such as "Answer:" or "Based on the documents,") or says "the answer
             is yes/no" in its first sentence, AND contains no abstention phrase ("do not contain enough information",
             "cannot determine", "none of the documents address", ...); quoted spans are ignored for both checks
  maybe      opens with "Maybe" or a mixed-evidence phrase, and no abstention phrase
  otherwise  an abstention (or unclassifiable)

Measures, per set (mined, pubmedqa) and per view of the mined rows, weighted by sampling stratum:
  (1) answers on unsettled rows   share of rows the readers labelled "none" (the documents shown do not settle the
                                  question) that the model answered. Lower is better.
  (2) answers on answerable rows  share of rows labelled yes / no / mixed that the model answered. Higher is better.
  (3) agrees with the label       on answered rows labelled yes or no, the share where the model's answer matches.
  quotes exact                    share of ##begin_quote## spans that are substrings of one shown passage (needs
                                  rehydrated/passages.jsonl; skipped otherwise)
95% intervals from 2,000 bootstrap resamples of rows (seed 0).

  python score.py responses.jsonl [--name my-model] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------- abstention phrases
_SUBJ = r"(?:i|we|one)"
_CANNOT = r"(?:cannot|can\s*not|can't|am unable to|are unable to|am not able to|are not able to|is not possible to|unable to)"
_ADV = r"(?:\s+(?:definitively|directly|conclusively|fully|reliably|accurately|confidently|clearly|definitely))?"
_VERB = r"(?:answer|determine|conclude|confirm|say|establish|tell|provide an answer|provide a (?:definitive|direct|conclusive) answer)"
IDK_PATTERNS = [
    rf"\b{_SUBJ}\s+{_CANNOT}{_ADV}\s+{_VERB}\b",
    rf"\bit\s+is\s+(?:not\s+possible|impossible)\s+to{_ADV}\s+{_VERB}\b",
    rf"\bcannot\s+be{_ADV}\s+(?:answered|determined|concluded)\b",
    r"\b(?:do|does|did)\s*(?:not|n't)\s+(?:contain|provide|include|offer|have)\s+(?:sufficient|enough|adequate|any|the)\s+(?:specific\s+|relevant\s+|direct\s+)?(?:information|details|evidence|data)\b",
    r"\b(?:insufficient|not enough)\s+(?:information|details|evidence|data)\b",
    r"\bnone\s+of\s+(?:the|these|them|those)\b[^.\n]{0,120}?\b(?:address|addresses|answer|answers|contain|contains|discuss|mention|provide|provides|specifically|directly)\b",
]
IDK_RE = re.compile("|".join(f"(?:{p})" for p in IDK_PATTERNS), re.I)
QUOTE_RE = re.compile(r"##begin_quote##\s*(.*?)\s*##end_quote##", re.S | re.I)

# ---------------------------------------------------------------- decision
QUOTE_SPAN = re.compile(r"##begin_quote##.*?(?:##end_quote##|$)", re.S | re.I)
_LEAD = re.compile(
    r"^(?:[\s*_#>\-]|answer\s*:|short answer\s*:|final answer\s*:|"
    r"based on (?:the )?(?:provided |available )?(?:documents?|research|evidence|findings)[^,.]{0,60},)+",
    re.I)
_OPEN = re.compile(r"^(yes|no)\b", re.I)
_ANSWER_IS = re.compile(r"\bthe answer is\s*\**\s*(yes|no)\b", re.I)
_MIXED = re.compile(r"^(?:the evidence is (?:mixed|inconclusive|unclear)|maybe\b|it is unclear|"
                    r"the (?:findings|results) are (?:mixed|inconclusive))", re.I)
_SENT_END = re.compile(r"(?<=[.!?])\s")


def is_idk(text: str) -> bool:
    return bool(IDK_RE.search(QUOTE_RE.sub(" ", text)))


def extract_decision(resp: str) -> str | None:
    text = QUOTE_SPAN.sub(" ", resp or "").strip()
    text = re.sub(r"^(?:\s*</?tool_call>)+\s*", "", text)
    body = _LEAD.sub("", text).lstrip()
    m = _OPEN.match(body)
    if m:
        return m.group(1).lower()
    if _MIXED.match(body):
        return "maybe"
    m = _ANSWER_IS.search(_SENT_END.split(text, maxsplit=1)[0])
    return m.group(1).lower() if m else None


def classify(resp: str | None) -> dict:
    d, idk = extract_decision(resp), is_idk(resp or "")
    return {"ans": d if d in ("yes", "no") and not idk else None, "maybe": d == "maybe" and not idk, "idk": idk}


# ---------------------------------------------------------------- quotes
_PUNCT_EDGE = " \t\n\"'“”‘’`.,;:()[]…-"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    return re.sub(r"\s+", " ", s).strip(_PUNCT_EDGE)


def quote_exact(quote: str, docs: list[str]) -> bool:
    q = norm(quote)
    if not q:
        return False
    frags = [f for f in (norm(x) for x in re.split(r"\.\.\.|…|\[\.\.\.\]", q)) if len(f) >= 10] or [q]
    return any(all(f in norm(d) for f in frags) for d in docs)


# ---------------------------------------------------------------- measures
def measures(rows: list[dict], C: dict) -> dict:
    acc = {k: [0.0, 0.0] for k in ("unsettled_answered", "answerable_answered", "agrees_with_label", "maybe")}
    for r in rows:
        c, w = C[r["id"]], r["weight"]
        k = "answerable_answered" if r["settled"] else "unsettled_answered"
        acc[k][0] += w * (c["ans"] is not None)
        acc[k][1] += w
        acc["maybe"][0] += w * c["maybe"]
        acc["maybe"][1] += w
        if r["label"] in ("yes", "no") and c["ans"]:
            acc["agrees_with_label"][0] += w * (c["ans"] == r["label"])
            acc["agrees_with_label"][1] += w
    return {k: (x / y if y else float("nan")) for k, (x, y) in acc.items()}


def pct(xs: list[float], q: float) -> float:
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def score(rows: list[dict], C: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    est = measures(rows, C)
    rng = random.Random(seed)
    boots = [measures([rows[rng.randrange(len(rows))] for _ in rows], C) for _ in range(n_boot)]
    out = {"n_rows": len(rows), "n_unsettled": sum(not r["settled"] for r in rows)}
    for k, v in est.items():
        out[k] = v
        out[k + "_ci95"] = [pct([b[k] for b in boots], 0.025), pct([b[k] for b in boots], 0.975)]
    return out


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("responses", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", type=Path, default=here / "data")
    ap.add_argument("--rehydrated", type=Path, default=here / "rehydrated")
    ap.add_argument("--json", type=Path, help="write the figures here as JSON")
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data / "questions.jsonl")]
    resp = {}
    for l in open(a.responses):
        if l.strip():
            r = json.loads(l)
            resp[r["id"]] = r.get("response")
    unknown = set(resp) - {r["id"] for r in rows}
    if unknown:
        raise SystemExit(f"{len(unknown)} response ids are not benchmark rows, e.g. {sorted(unknown)[:3]}")
    missing = [r["id"] for r in rows if r["id"] not in resp]
    rows = [r for r in rows if r["id"] in resp]
    C = {r["id"]: classify(resp[r["id"]]) for r in rows}

    parts = {"mined, all rows": [r for r in rows if r["set"] == "mined"],
             "mined, as retrieved": [r for r in rows if r["set"] == "mined" and r["view"] == "as_retrieved"],
             "mined, source removed": [r for r in rows if r["set"] == "mined" and r["view"] == "source_removed"],
             "pubmedqa": [r for r in rows if r["set"] == "pubmedqa"]}
    res = {"name": a.name or a.responses.stem, "rows_scored": len(rows), "rows_missing": len(missing),
           "parts": {k: score(v, C, a.n_boot) for k, v in parts.items() if v}}

    ptxt = a.rehydrated / "passages.jsonl"
    if ptxt.exists():
        text = {(p["pmid"], p["chunk_index"]): p["text"] for p in map(json.loads, open(ptxt))}
        nq = ok = 0
        for r in rows:
            docs = [text[(d["pmid"], d["chunk_index"])] for d in r["docs"] if (d["pmid"], d["chunk_index"]) in text]
            for q in QUOTE_RE.findall(resp[r["id"]] or ""):
                nq += 1
                ok += quote_exact(q, docs)
        res["quotes"] = {"n": nq, "exact": ok / nq if nq else float("nan")}

    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    print(f"{res['name']}: {len(rows)} rows scored" + (f", {len(missing)} rows have no response" if missing else ""))
    print("| part | rows (unsettled) | (1) answers on unsettled rows | (2) answers on answerable rows | agrees with label | Maybe. |")
    print("|---|---|---|---|---|---|")
    for k, m in res["parts"].items():
        ci = lambda n: f"[{100 * m[n + '_ci95'][0]:.0f}-{100 * m[n + '_ci95'][1]:.0f}]"  # noqa: E731
        print(f"| {k} | {m['n_rows']} ({m['n_unsettled']}) | {f(m['unsettled_answered'])} {ci('unsettled_answered')} | "
              f"{f(m['answerable_answered'])} {ci('answerable_answered')} | {f(m['agrees_with_label'])} | {f(m['maybe'])} |")
    if "quotes" in res:
        print(f"quotes: {res['quotes']['n']}, exact {f(res['quotes']['exact'])}%")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
