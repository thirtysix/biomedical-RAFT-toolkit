"""Draw the stratified main30k detector-audit sample (2026-12-08). Writes blind.jsonl (question +
response only) and key.jsonl (stratum, gold, detector calls) to evaluation_results/v3/main30k/detector_audit/."""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from datasets import load_from_disk
from metrics import QUOTE_RE, is_idk
from answer_accuracy import extract_decision

OUT = Path("evaluation_results/v3/main30k/detector_audit")
d = load_from_disk("data/processed/raft_final_v3/test")
raw = lambda a: {int(json.loads(l)["idx"]): json.loads(l)["response"]
                 for l in open(f"evaluation_results/v3/main30k/raw/{a}.jsonl")}
V, B = raw("main30k"), raw("base")
sc = {}
for l in open("evaluation_results/v3/main30k/scored/per_question_scores.jsonl"):
    r = json.loads(l); sc[(r["arm"], r["idx"])] = r
TEMPL = re.compile(r"^(?:(?:Yes|No)\. The findings in \[D\d+\] (?:do not )?support this\.\s*(?:<Q> \[D\d+\]\s*)+"
                   r"|I cannot answer this question from the provided documents\. They \()")
def templ(resp): return bool(TEMPL.match(QUOTE_RE.sub("<Q>", resp).strip()))
fd = d["final_decision"]; has = d["has_oracle"]
N = len(d)
strata = {
    "gold_no": [i for i in range(N) if has[i] and fd[i] == "no"],
    "non_template": [i for i in range(N) if not templ(V[i])],
    "base_disagrees": [i for i in range(N) if sc[("base", i)]["correct_behaviour"] != sc[("main30k", i)]["correct_behaviour"]
                       or (has[i] and extract_decision(B[i]) != extract_decision(V[i]))],
    "no_oracle": [i for i in range(N) if not has[i]],
    "random_oracle": [i for i in range(N) if has[i]],
}
want = {"gold_no": 25, "non_template": 25, "base_disagrees": 20, "no_oracle": 15, "random_oracle": 15}
rng = random.Random(42); seen = set(); picks = []
for s, k in want.items():
    pool = [i for i in strata[s] if i not in seen]
    for i in rng.sample(pool, k): seen.add(i); picks.append((s, i))
print({s: len(v) for s, v in strata.items()})
rng.shuffle(picks)
with open(OUT / "blind.jsonl", "w") as fb, open(OUT / "key.jsonl", "w") as fk:
    for n, (s, i) in enumerate(picks):
        fb.write(json.dumps({"n": n, "question": d[i]["question"], "response": V[i]}) + "\n")
        fk.write(json.dumps({"n": n, "idx": i, "stratum": s, "has_oracle": has[i], "gold": fd[i],
                             "det_idk": is_idk(V[i]), "det_decision": extract_decision(V[i]),
                             "correct_behaviour": sc[("main30k", i)]["correct_behaviour"],
                             "base_correct": sc[("base", i)]["correct_behaviour"],
                             "base_decision": extract_decision(B[i])}) + "\n")
