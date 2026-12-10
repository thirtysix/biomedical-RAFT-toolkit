"""Pre-tokenize v3 RAFT rows and draw nested training samples (local, CPU, 0 BU).

Step 1 (--tokenize): tokenize every train row of data/processed/raft_final_v3 (and the
validation rows) with the base tokenizer's chat template; cache to <out>/tok_{split}.npz:
  tokens   int32, all rows concatenated
  offsets  int64, row i = tokens[offsets[i]:offsets[i+1]]
  plen     int32, prompt length (system + user + "<|im_start|>assistant\\n")
Labels are derived at train time: positions plen .. len-2 (the answer and <|im_end|>;
the final "\\n" after <|im_end|> is not trained).

Step 2 (--sample N --name X): pick N train rows of at most --max_len tokens. Strata:
no-oracle rows (pubmedqa, bioasq), bioasq oracle rows, pubmedqa oracle rows by gold
decision (yes / no / maybe). Each stratum is shuffled once with a fixed seed and taken
from the front, so a smaller sample is a subset of a larger one (pilot inside main run).
Gold "no" is oversampled to --frac_no of the pubmedqa oracle rows (natural: 7.3%).
Writes <out>/<name>.npz (rows in shuffled order) + <name>.json (manifest with counts, md5).
"""
import argparse
import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from datasets import load_from_disk

TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
_tok = None


def _init():
    global _tok
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(TOKENIZER)


def _encode(msgs):
    assert msgs[-1]["role"] == "assistant", msgs[-1]["role"]
    full = _tok.apply_chat_template(msgs, tokenize=False)
    prompt = _tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    assert full.startswith(prompt)
    p_ids = _tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = _tok(full, add_special_tokens=False)["input_ids"]
    assert f_ids[: len(p_ids)] == p_ids, "prompt is not a token prefix"
    assert f_ids[-2] == 151645 and _tok.decode(f_ids[-1:]) == "\n", "expected <|im_end|>\\n at end"
    tgt = _tok.decode(f_ids[len(p_ids): -2])
    mismatch = None if tgt == msgs[-1]["content"] else {"target": msgs[-1]["content"], "decoded": tgt}
    return np.asarray(f_ids, dtype=np.int32), len(p_ids), mismatch


def tokenize(data, out, split, procs):
    ds = load_from_disk(f"{data}/{split}")
    msgs = ds["messages"]
    with Pool(procs, initializer=_init) as pool:
        res = pool.map(_encode, msgs, chunksize=256)
    lens = np.array([len(r[0]) for r in res], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    tokens = np.concatenate([r[0] for r in res])
    plen = np.array([r[1] for r in res], dtype=np.int32)
    bad = [(i, r[2]) for i, r in enumerate(res) if r[2] is not None]
    json.dump([{"row": i, **m} for i, m in bad[:50]], open(out / f"mismatch_{split}.json", "w"), indent=1)
    print(f"{split}: {len(bad)} rows whose label tokens do not decode to the target "
          f"(first 50 in mismatch_{split}.json)", flush=True)
    np.savez(out / f"tok_{split}.npz", tokens=tokens, offsets=offsets, plen=plen)
    q = np.percentile(lens, [50, 90, 95, 99, 100]).astype(int).tolist()
    tl = lens - plen - 1
    print(f"{split}: {len(lens)} rows, total len p50/p90/p95/p99/max {q}, "
          f"<=2048 {np.mean(lens <= 2048):.3f} <=3072 {np.mean(lens <= 3072):.3f} <=4096 {np.mean(lens <= 4096):.3f}, "
          f"trained tokens p50 {int(np.median(tl))} max {int(tl.max())}", flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sample(data, out, n, name, max_len, frac_no, seed):
    tr = load_from_disk(f"{data}/train").select_columns(["has_oracle", "source", "final_decision"])
    z = np.load(out / "tok_train.npz")
    offsets, plen = z["offsets"], z["plen"]
    lens = np.diff(offsets)
    has_o = np.array(tr["has_oracle"])
    src = np.array(tr["source"])
    dec = np.array([d or "" for d in tr["final_decision"]])
    ok = lens <= max_len

    strata = {
        "no_oracle|pubmedqa": ~has_o & (src == "pubmedqa"),
        "no_oracle|bioasq": ~has_o & (src == "bioasq"),
        "oracle|bioasq": has_o & (src == "bioasq"),
        "oracle|pubmedqa|yes": has_o & (src == "pubmedqa") & (dec == "yes"),
        "oracle|pubmedqa|no": has_o & (src == "pubmedqa") & (dec == "no"),
        "oracle|pubmedqa|maybe": has_o & (src == "pubmedqa") & (dec == "maybe"),
    }
    covered = np.zeros(len(lens), bool)
    for m in strata.values():
        assert not (covered & m).any()
        covered |= m
    assert covered.all(), f"{(~covered).sum()} rows in no stratum: {set(src[~covered])}"
    pool = {k: np.flatnonzero(m & ok) for k, m in strata.items()}
    nat = {k: int(m.sum()) for k, m in strata.items()}

    # Natural shares for no-oracle and bioasq; pubmedqa oracle split by decision with "no"
    # raised to frac_no and maybe kept at its natural share.
    total = sum(nat.values())
    want = {k: n * nat[k] / total for k in ["no_oracle|pubmedqa", "no_oracle|bioasq", "oracle|bioasq"]}
    pq = n - sum(want.values())
    pq_nat = nat["oracle|pubmedqa|yes"] + nat["oracle|pubmedqa|no"] + nat["oracle|pubmedqa|maybe"]
    want["oracle|pubmedqa|maybe"] = pq * nat["oracle|pubmedqa|maybe"] / pq_nat
    want["oracle|pubmedqa|no"] = pq * frac_no
    want["oracle|pubmedqa|yes"] = pq - want["oracle|pubmedqa|maybe"] - want["oracle|pubmedqa|no"]
    cnt = {k: int(np.floor(v)) for k, v in want.items()}
    for k in sorted(want, key=lambda k: want[k] - cnt[k], reverse=True)[: n - sum(cnt.values())]:
        cnt[k] += 1
    assert sum(cnt.values()) == n

    picked = []
    for i, k in enumerate(sorted(pool)):
        rng = np.random.default_rng([seed, i])
        perm = rng.permutation(pool[k])
        assert cnt[k] <= len(perm), f"{k}: want {cnt[k]}, only {len(perm)} rows <= {max_len} tokens"
        picked.append(perm[: cnt[k]])
    rows = np.concatenate(picked)
    rows = np.random.default_rng([seed, 99]).permutation(rows)  # training order

    all_tok = z["tokens"]  # NpzFile re-reads the array on every z[...] access
    toks = np.concatenate([all_tok[offsets[r]:offsets[r + 1]] for r in rows]).astype(np.int32)
    l = lens[rows]
    new_off = np.concatenate([[0], np.cumsum(l)])
    path = out / f"{name}.npz"
    np.savez(path, tokens=toks, offsets=new_off, plen=plen[rows], row_idx=rows.astype(np.int32))
    man = {
        "name": name, "n": n, "max_len": max_len, "frac_no": frac_no, "seed": seed,
        "data": data, "tokenizer": TOKENIZER, "counts": cnt, "natural_counts": nat,
        "eligible_counts": {k: int(len(v)) for k, v in pool.items()},
        "tokens_total": int(l.sum()), "tokens_trained": int((l - plen[rows] - 1).sum()),
        "len_p50_p95_max": np.percentile(l, [50, 95, 100]).astype(int).tolist(),
        "npz_md5": md5(path),
    }
    json.dump(man, open(out / f"{name}.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/raft_final_v3")
ap.add_argument("--out", default="runs/v3/data")
ap.add_argument("--tokenize", action="store_true")
ap.add_argument("--procs", type=int, default=6)
ap.add_argument("--splits", default="validation,train")
ap.add_argument("--sample", type=int, default=None)
ap.add_argument("--name", default=None)
ap.add_argument("--max_len", type=int, default=3072)
ap.add_argument("--frac_no", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
if a.tokenize:
    for split in a.splits.split(","):
        tokenize(a.data, out, split, a.procs)
if a.sample:
    sample(a.data, out, a.sample, a.name or f"train_{a.sample}", a.max_len, a.frac_no, a.seed)
