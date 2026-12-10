"""Draw the v4 hand-audit sample (2026-12-09): 30 gold-no + 30 random oracle rows of the v4 test (seed 42).
blind.jsonl: question, oracle text, v4 response (no gold, no arm labels). key.jsonl: idx, stratum, gold, v4/base
decisions. Out: evaluation_results/v4/audit/hand/."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "eval11k"))
from datasets import load_from_disk
from answer_accuracy import extract_decision
OUT = Path("evaluation_results/v4/audit/hand"); OUT.mkdir(parents=True, exist_ok=True)
d = load_from_disk("data/processed/raft_final_v4/test")
raw = lambda a: {int(json.loads(l)["idx"]): json.loads(l)["response"] for l in open(f"evaluation_results/v4/raw/v4test/{a}.jsonl")}
V, B = raw("v4"), raw("base")
fd, has = d["final_decision"], d["has_oracle"]
rng = random.Random(42)
no = [i for i in range(len(d)) if has[i] and fd[i] == "no"]
pick = [("gold_no", i) for i in rng.sample(no, 30)]
rest = [i for i in range(len(d)) if has[i] and fd[i] in ("yes", "no") and i not in {p for _, p in pick}]
pick += [("random_oracle", i) for i in rng.sample(rest, 30)]
rng.shuffle(pick)
with open(OUT / "blind.jsonl", "w") as fb, open(OUT / "key.jsonl", "w") as fk:
    for k, (st, i) in enumerate(pick):
        r = d[i]; orc = next(x for x in r["documents"] if x["is_oracle"])
        fb.write(json.dumps({"item": k, "question": r["question"], "oracle_id": orc["id"], "oracle_text": orc["text"], "response": V[i]}) + "\n")
        fk.write(json.dumps({"item": k, "idx": i, "stratum": st, "gold": fd[i], "v4_decision": extract_decision(V[i]), "base_decision": extract_decision(B[i])}) + "\n")
print(len(pick))
