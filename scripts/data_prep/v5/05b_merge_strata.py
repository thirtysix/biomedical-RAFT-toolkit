#!/usr/bin/env python3
"""v5 mined corpus: merge per-stratum abstract draws (05_sample_abstracts.py) into one mining queue.

Rows are interleaved in proportion to the strata sizes, so any prefix of the queue (a mining run cut
short, or run in tranches with --limit) has the same mix as the whole. Duplicate PMIDs across strata
keep their first stratum.

  05b_merge_strata.py OUT.jsonl review/abstracts.jsonl random/abstracts.jsonl
"""
import json
import sys
from collections import Counter

out, files = sys.argv[1], sys.argv[2:]
strata = [[json.loads(l) for l in open(f)] for f in files]
total = sum(len(s) for s in strata)
pos = [0] * len(strata)
seen, rows = set(), []
while any(pos[i] < len(s) for i, s in enumerate(strata)):
    # next row from the stratum that is furthest behind its share
    i = min((k for k in range(len(strata)) if pos[k] < len(strata[k])), key=lambda k: pos[k] / len(strata[k]))
    r = strata[i][pos[i]]
    pos[i] += 1
    if r["id"] not in seen:
        seen.add(r["id"])
        rows.append(r)
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(json.dumps({"rows": len(rows), "dropped_duplicates": total - len(rows),
                  "strata": Counter(r["stratum"] for r in rows),
                  "first_1000": Counter(r["stratum"] for r in rows[:1000])}))
