#!/usr/bin/env python3
"""v4 audit: are test distractors familiar from the 30k training sample (test oracles never are)? Does
v4 accuracy depend on that? Also where the 1,000 expert-labelled pqa_labeled questions sit. 2026-12-09."""
import json, re, numpy as np
from collections import defaultdict
from datasets import load_from_disk
def norm(q): return re.sub(r"[^a-z0-9]+"," ",q.lower()).strip()
dd=load_from_disk("data/processed/raft_final_v4")
idx=np.load("runs/v4/data/train_30000.npz")["row_idx"]
tr=dd["train"].select(sorted(idx.tolist())).select_columns(["documents"])
seen_any=set(); seen_oracle=set()
for docs in tr["documents"]:
    for d in docs:
        seen_any.add(d["text"])
        if d["is_oracle"]: seen_oracle.add(d["text"])
test=dd["test"].to_list()
sc={}
for l in open("evaluation_results/v4/scored/v4test/per_question_scores.jsonl"):
    s=json.loads(l); sc[(s["arm"],s["idx"])]=s
out={}
orc_seen=sum(1 for r in test for d in r["documents"] if d["is_oracle"] and d["text"] in seen_any)
out["test_oracles_seen_in_30k_any_role"]=orc_seen
fr=[]; 
for i,r in enumerate(test):
    dist=[d for d in r["documents"] if not d["is_oracle"]]
    f=np.mean([d["text"] in seen_any for d in dist]); fo=np.mean([d["text"] in seen_oracle for d in dist])
    fr.append((i,r["has_oracle"],f,fo))
out["mean_frac_distractors_seen_30k"]=round(float(np.mean([x[2] for x in fr])),3)
out["mean_frac_distractors_seen_as_oracle_30k"]=round(float(np.mean([x[3] for x in fr])),3)
for h in (False,True):
    b=defaultdict(list)
    for i,ho,f,fo in fr:
        if ho!=h: continue
        k="none_seen" if f==0 else ("all_seen" if f==1 else "some_seen")
        b[k].append(i)
    out[f"has_oracle={h}"]={k:{"n":len(v),**{arm:round(100*np.mean([sc[(arm,i)]["correct_behaviour"] for i in v]),1) for arm in ("base","v4")}} for k,v in sorted(b.items())}
# pqa_labeled placement
lab=set()
ds=load_from_disk("data/raw/pubmedqa/pqa_labeled")
for s in ds.values(): lab.update(norm(q) for q in s["question"])
out["pqa_labeled_total"]=len(lab)
for sp in ("train","validation","test"):
    out[f"pqa_labeled_in_{sp}"]=sum(norm(q) in lab for q in dd[sp]["question"])
out["pqa_labeled_in_30k_sample"]=sum(norm(q) in lab for q in dd["train"].select(sorted(idx.tolist()))["question"])
print(json.dumps(out,indent=1))
json.dump(out,open("evaluation_results/v4/audit/novelty_and_pqa_labeled.json","w"),indent=1)
