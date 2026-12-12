"""LoRA fine-tune of Qwen3-4B-Instruct-2507 on pre-tokenized v3 RAFT rows (Roihu GH200).

Plain transformers + PEFT (no Unsloth: untested on ARM). Speed choices:
  - padding-free batches: rows concatenated into one sequence with position_ids that
    restart per row; flash-attention-2 then attends within each row only;
  - lm_head + cross-entropy only at trained positions (answer tokens), so no full-vocab
    logits for the ~95% of tokens that are prompt;
  - no gradient checkpointing by default, no evaluation during training.

Modes:
  --mode check : versions, sparse-vs-full loss equality on real batches, then a short
                 throughput sweep over --bench "bs:ckpt,..." (OOM is caught and recorded).
  --mode train : train on --data (npz from prepare_data.py), save the adapter to --out,
                 then report loss on --val_rows validation rows. With --max_tokens, micro-batches
                 are capped by tokens, not rows (memory scales with tokens), and a preflight
                 forward+backward on a near-worst-case batch runs first (no optimizer step).
Writes <out>/run_stats.json in both modes.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["check", "train"], required=True)
ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--data", default=None, help="train npz")
ap.add_argument("--val", default=None, help="tok_validation.npz")
ap.add_argument("--val_rows", type=int, default=500)
ap.add_argument("--max_len", type=int, default=3072)
ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=8, help="rows per micro-batch (ignored in train if --max_tokens)")
ap.add_argument("--max_tokens", type=int, default=0,
                help="train: token budget per micro-batch (rows packed greedily in shuffled order); 0 = --bs rows")
ap.add_argument("--grad_accum", type=int, default=2)
ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing")
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--warmup_ratio", type=float, default=0.05)
ap.add_argument("--weight_decay", type=float, default=0.01)
ap.add_argument("--max_grad_norm", type=float, default=0.3)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lora_r", type=int, default=32)
ap.add_argument("--lora_alpha", type=int, default=32)
ap.add_argument("--attn", default="flash_attention_2")
ap.add_argument("--bench", default="4:0,8:0,16:0,16:1", help="check mode: bs:ckpt list")
ap.add_argument("--bench_steps", type=int, default=12)
ap.add_argument("--log_every", type=int, default=10)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--save_epochs", action="store_true",
                help="save the adapter (adapter_e<k>) and the val loss after every pass over the data")
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # cpu: local logic test only
stats = {"args": vars(a)}


def peak_gb():
    return round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else 0.0


def dump():
    json.dump(stats, open(out / "run_stats.json", "w"), indent=1)


class Rows(Dataset):
    def __init__(self, path, max_len, limit=None):
        z = np.load(path)
        self.tok, self.off, self.plen = z["tokens"], z["offsets"], z["plen"]
        keep = np.flatnonzero(np.diff(self.off) <= max_len)
        self.idx = keep[:limit] if limit else keep
        self.dropped = len(self.off) - 1 - len(keep)
        self.lens = np.diff(self.off)[self.idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = self.idx[i]
        ids = torch.from_numpy(self.tok[self.off[r]:self.off[r + 1]].astype(np.int64))
        lab = torch.full_like(ids, -100)
        p = int(self.plen[r])
        lab[p:-1] = ids[p:-1]  # answer + <|im_end|>; not the trailing "\n"
        return ids, lab


def collate(batch):
    """One flat sequence; position_ids restart per row; labels already -100 on row starts."""
    ids = torch.cat([b[0] for b in batch]).unsqueeze(0)
    lab = torch.cat([b[1] for b in batch]).unsqueeze(0)
    pos = torch.cat([torch.arange(len(b[0])) for b in batch]).unsqueeze(0)
    return ids, lab, pos


def token_batches(lens, max_tokens, gen):
    """Shuffle, then cut the stream into consecutive micro-batches of <= max_tokens tokens."""
    batches, cur, n = [], [], 0
    for i in torch.randperm(len(lens), generator=gen).tolist():
        L = int(lens[i])
        if cur and n + L > max_tokens:
            batches.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += L
    if cur:
        batches.append(cur)
    return batches


class EpochOrder:
    """The micro-batches in a new order on every pass (their composition stays as first drawn, so the
    number of micro-batches, and with it the step count, is fixed)."""

    def __init__(self, batches, gen):
        self.batches, self.gen, self.first = batches, gen, True

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        if self.first:  # pass 1 exactly as before this class existed
            self.first = False
            return iter(self.batches)
        return iter([self.batches[i] for i in torch.randperm(len(self.batches), generator=self.gen).tolist()])


def worst_batch(lens, max_tokens):
    """Longest rows first, adding each that still fits: a batch with close to max_tokens tokens."""
    cur, n = [], 0
    for i in np.argsort(-lens, kind="stable").tolist():
        if n + int(lens[i]) <= max_tokens:
            cur.append(i)
            n += int(lens[i])
    return cur


def load_model(ckpt):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn)
    m.config.use_cache = False
    if ckpt:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, use_rslora=True, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    m = get_peft_model(m, cfg).to(dev)
    return m


def parts(m):
    causal = m.get_base_model()  # Qwen3ForCausalLM with LoRA layers injected
    return causal.model, causal.lm_head


def sparse_loss(m, ids, lab, pos):
    """Mean CE over trained positions, computing logits only there. Returns (sum, count)."""
    body, head = parts(m)
    h = body(input_ids=ids, position_ids=pos).last_hidden_state  # [1, T, H]
    tgt = lab[:, 1:]
    sel = tgt != -100
    logits = head(h[:, :-1][sel]).float()
    s = F.cross_entropy(logits, tgt[sel], reduction="sum")
    return s, int(sel.sum())


def full_loss(m, ids, lab, pos):
    logits = m(input_ids=ids, position_ids=pos).logits[:, :-1].float()
    tgt = lab[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                           reduction="sum"), int((tgt != -100).sum())


def versions():
    import peft
    import transformers
    v = {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
         "peft": peft.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
         "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if torch.cuda.is_available() else 0}
    try:
        import flash_attn
        v["flash_attn"] = flash_attn.__version__
    except Exception as e:  # noqa: BLE001
        v["flash_attn"] = f"MISSING: {e}"
    print(json.dumps(v), flush=True)
    return v


@torch.no_grad()
def val_loss(m, ds, bs):
    m.eval()
    tot, n = 0.0, 0
    for ids, lab, pos in DataLoader(ds, batch_size=bs, collate_fn=collate):
        s, c = sparse_loss(m, ids.to(dev), lab.to(dev), pos.to(dev))
        tot += s.item()
        n += c
    m.train()
    return tot / max(n, 1)


def bench(ds, bs, ckpt):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = load_model(ckpt)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-5)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=collate, num_workers=2)
    it = iter(dl)
    res = {"bs": bs, "ckpt": ckpt}
    try:
        times, toks = [], 0
        for step in range(a.bench_steps):
            ids, lab, pos = (t.to(dev) for t in next(it))
            torch.cuda.synchronize()
            t0 = time.time()
            s, c = sparse_loss(m, ids, lab, pos)
            (s / c).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if step >= 2:  # warm-up excluded
                times.append(time.time() - t0)
                toks += ids.numel()
        res.update(tokens_per_s=round(toks / sum(times)), rows_per_s=round(bs * len(times) / sum(times), 2),
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    except torch.cuda.OutOfMemoryError:
        res.update(oom=True, peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print(json.dumps(res), flush=True)
    del m, opt
    torch.cuda.empty_cache()
    return res


if a.mode == "check":
    stats["versions"] = versions()
    ds = Rows(a.data, a.max_len)
    m = load_model(False)
    # 1) sparse loss == full loss; 2) packed batch == rows one at a time (attention stays in-row)
    batch = [ds[i] for i in range(4)]
    ids, lab, pos = (t.to(dev) for t in collate(batch))
    with torch.no_grad():
        s1, c1 = sparse_loss(m, ids, lab, pos)
        s2, c2 = full_loss(m, ids, lab, pos)
        singles = [sparse_loss(m, *(t.to(dev) for t in collate([b]))) for b in batch]
        # Hidden states of row 2 inside the packed batch vs row 2 alone: if attention leaked
        # across rows, its first positions would differ completely from the solo run.
        body, _ = parts(m)
        h_pack = body(input_ids=ids, position_ids=pos).last_hidden_state[0].float()
        n0, n1 = len(batch[0][0]), len(batch[1][0])
        ids1, _, pos1 = (t.to(dev) for t in collate([batch[1]]))
        h_solo = body(input_ids=ids1, position_ids=pos1).last_hidden_state[0].float()
        cos = F.cosine_similarity(h_pack[n0:n0 + n1], h_solo, dim=-1)
    s3 = sum(x[0].item() for x in singles)
    chk = {"sparse": s1.item() / c1, "full": s2.item() / c2, "one_by_one": s3 / c1, "n_trained": c1,
           "row2_cos_min_first16": cos[:16].min().item(), "row2_cos_mean": cos.mean().item()}
    chk["ok"] = (abs(chk["sparse"] - chk["full"]) < 2e-3 and abs(chk["sparse"] - chk["one_by_one"]) < 2e-2
                 and chk["row2_cos_min_first16"] > 0.98)
    print("LOSS CHECK", json.dumps(chk), flush=True)
    stats["loss_check"] = chk
    dump()
    del m
    torch.cuda.empty_cache()
    stats["bench"] = []
    for spec in filter(None, a.bench.split(",")):
        bs, ck = spec.split(":")
        stats["bench"].append(bench(ds, int(bs), bool(int(ck))))
        dump()
    print("CHECK DONE", "OK" if chk["ok"] else "LOSS CHECK FAILED", flush=True)
    raise SystemExit(0 if chk["ok"] else 1)

# ---- train ----
from transformers import get_cosine_schedule_with_warmup  # noqa: E402

stats["versions"] = versions()
ds = Rows(a.data, a.max_len)
val = Rows(a.val, a.max_len, limit=a.val_rows) if a.val else None
print(f"train rows {len(ds)} (dropped {ds.dropped} > {a.max_len} tokens)", flush=True)
m = load_model(a.ckpt)
m.print_trainable_parameters()
params = [p for p in m.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.999))
g = torch.Generator().manual_seed(a.seed)
if a.max_tokens:
    batches = token_batches(ds.lens, a.max_tokens, g)
    bt = np.array([ds.lens[b].sum() for b in batches])
    stats["batching"] = {"max_tokens": a.max_tokens, "micro_batches": len(batches),
                         "rows_per_micro_mean": round(len(ds) / len(batches), 2),
                         "tokens_per_micro_mean": int(bt.mean()), "tokens_per_micro_max": int(bt.max())}
    print("batching", json.dumps(stats["batching"]), flush=True)
    # Preflight: the most tokens any micro-batch can hold, forward + backward, no optimizer step.
    wb = worst_batch(ds.lens, a.max_tokens)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    try:
        ids, lab, pos = (t.to(dev) for t in collate([ds[i] for i in wb]))
        s, c = sparse_loss(m, ids, lab, pos)
        (s / max(c, 1)).backward()
        stats["preflight"] = {"rows": len(wb), "tokens": int(ids.numel()), "peak_mem_gb": peak_gb()}
    except torch.cuda.OutOfMemoryError:
        stats["preflight"] = {"rows": len(wb), "tokens": int(ds.lens[wb].sum()), "oom": True, "peak_mem_gb": peak_gb()}
        print("PREFLIGHT OOM", json.dumps(stats["preflight"]), flush=True)
        dump()
        raise SystemExit(1)
    opt.zero_grad(set_to_none=True)
    del ids, lab, pos, s, c
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("preflight", json.dumps(stats["preflight"]), flush=True)
    dl = DataLoader(ds, batch_sampler=EpochOrder(batches, g), collate_fn=collate, num_workers=4, pin_memory=True)
else:
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, generator=g, collate_fn=collate, num_workers=4,
                    drop_last=False, pin_memory=True)
steps = math.ceil(len(dl) * a.epochs / a.grad_accum)
sched = get_cosine_schedule_with_warmup(opt, int(a.warmup_ratio * steps), steps)
stats.update(train_rows=len(ds), optimizer_steps=steps,
             effective_batch=round(len(ds) / len(dl) * a.grad_accum, 1) if a.max_tokens else a.bs * a.grad_accum)
if val is not None:
    stats["val_loss_before"] = val_loss(m, val, a.bs)
    print("val loss before", stats["val_loss_before"], flush=True)
dump()

m.train()
t_start = time.time()
step, micro, tok_seen = 0, 0, 0
acc_s, acc_c = 0.0, 0
log = []
done = False
epoch = 0
stats["epochs_saved"] = []
while not done:
    for ids, lab, pos in dl:
        ids, lab, pos = ids.to(dev, non_blocking=True), lab.to(dev, non_blocking=True), pos.to(dev, non_blocking=True)
        s, c = sparse_loss(m, ids, lab, pos)
        # Per-token mean over the whole accumulation window would need the count up front;
        # mean per micro-batch, averaged over the window, is the usual approximation.
        (s / max(c, 1) / a.grad_accum).backward()
        acc_s += s.item()
        acc_c += c
        tok_seen += ids.numel()
        micro += 1
        if micro % a.grad_accum:
            continue
        gn = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % a.log_every == 0 or step == steps:
            el = time.time() - t_start
            rec = {"step": step, "loss": round(acc_s / max(acc_c, 1), 4), "grad_norm": round(gn, 3),
                   "lr": sched.get_last_lr()[0], "tok_per_s": round(tok_seen / el), "elapsed_min": round(el / 60, 1),
                   "eta_min": round(el / step * (steps - step) / 60, 1),
                   "peak_mem_gb": peak_gb()}
            print(json.dumps(rec), flush=True)
            log.append(rec)
            acc_s, acc_c = 0.0, 0
        if step >= steps:
            done = True
            break
    epoch += 1
    if a.save_epochs and epoch <= math.ceil(a.epochs):
        m.save_pretrained(out / f"adapter_e{epoch}")
        rec = {"epoch": epoch, "step": step, "val_loss": val_loss(m, val, a.bs) if val is not None else None}
        stats["epochs_saved"].append(rec)
        print("epoch saved", json.dumps(rec), flush=True)

stats.update(train_minutes=round((time.time() - t_start) / 60, 1), tokens_seen=tok_seen, log=log)
m.save_pretrained(out / "adapter")
print("adapter saved", out / "adapter", flush=True)
if val is not None:
    stats["val_loss_after"] = val_loss(m, val, a.bs)
    print("val loss after", stats["val_loss_after"], flush=True)
dump()
