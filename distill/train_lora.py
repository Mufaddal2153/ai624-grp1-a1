#!/usr/bin/env python3
"""LoRA distillation of Qwen3-1.7B on teacher sessions (distill/build_dataset.py output). S9.

Loss: next-token cross-entropy on the teacher's outputs only (the dataset's character spans, incl. <|im_end|>);
the system prompt, user messages and tool outputs are context. One session = one sequence (batch size 1),
gradients accumulated over --grad-accum sessions.

Memory: a 16k-token session would need 16k x 151,936 x 4 B = 9.7 GB of logits, so the transformer body runs
once and the output layer is applied only at the trained positions. Gradient checkpointing keeps activations
to about one layer at a time.

  <venv-xpu>/python -m distill.train_lora --base hf/Qwen3-1.7B --data distill/data/teacher-8b-dev.jsonl \
      --out distill/runs/lora-r16 --epochs 2

Writes <out>/adapter (PEFT adapter), <out>/train_log.jsonl (one line per optimizer step) and <out>/config.json.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
import torch.utils.checkpoint
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
Q_CHUNK = 1024


def _attn_chunk(q, k, v, q0, scaling):
    """Causal attention of query rows q0..q0+len(q) against keys 0..q0+len(q) (batch 1, no padding)."""
    n = q.shape[-2]
    kk, vv = k[:, :, :q0 + n], v[:, :, :q0 + n]
    s = torch.matmul(q, kk.transpose(2, 3)) * scaling
    qi = torch.arange(q0, q0 + n, device=q.device)[:, None]
    ki = torch.arange(q0 + n, device=q.device)[None, :]
    s = s.masked_fill(ki > qi, float("-inf"))
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(p, vv)


def chunked_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Same result as eager causal attention, but the score matrix is built Q_CHUNK query rows at a time and each
    chunk is recomputed in backward (checkpoint), so no tensor ever has T x T entries. Needed on the Intel GPU:
    SDPA falls back to the full fp32 score matrix (16 heads x 9,343^2 x 4 B = 5.2 GiB) and a single allocation is
    capped at ~4 GiB. Batch size 1 and no padding (attention_mask is the plain causal mask), as in this script."""
    g = module.num_key_value_groups
    key = key.repeat_interleave(g, dim=1)
    value = value.repeat_interleave(g, dim=1)
    outs = []
    for q0 in range(0, query.shape[-2], Q_CHUNK):
        q = query[:, :, q0:q0 + Q_CHUNK]
        outs.append(torch.utils.checkpoint.checkpoint(_attn_chunk, q, key, value, q0, scaling, use_reentrant=False))
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None


AttentionInterface.register("chunked", chunked_attention)


def device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(dev):
    if dev.type == "xpu":
        torch.xpu.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def peak_mem_gib(dev):
    if dev.type == "xpu":
        return torch.xpu.max_memory_allocated() / 2 ** 30
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2 ** 30
    return float("nan")


def encode(tok, ex):
    """Token ids + target mask. Token t+1 is a target if it lies inside a teacher-output span."""
    enc = tok(ex["text"], add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    spans = ex["spans"]
    target = [False] * len(ids)
    j = 0
    for i, (a, b) in enumerate(offs):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        if j < len(spans) and a >= spans[j][0] and b <= spans[j][1] and b > a:
            target[i] = True
    return ids, target


def loss_on(model, ids, target, dev):
    """Mean CE over target tokens, computing logits only where needed."""
    x = torch.tensor([ids], device=dev)
    inner = model.base_model.model                     # Qwen3ForCausalLM under the PEFT wrapper
    h = inner.model(input_ids=x, use_cache=False).last_hidden_state[0]      # [T, hidden]
    tgt = torch.tensor(target[1:], device=dev)        # position t predicts token t+1
    hs = h[:-1][tgt]
    logits = inner.lm_head(hs).float()
    labels = x[0, 1:][tgt]
    return F.cross_entropy(logits, labels), int(tgt.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="HF checkpoint dir of Qwen3-1.7B (pinned revision)")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3, help="warm-up optimizer steps")
    ap.add_argument("--max-len", type=int, default=16384, help="sessions longer than this are skipped (reported)")
    ap.add_argument("--limit", type=int, help="use only the first N sessions (smoke test)")
    ap.add_argument("--tasks", help="comma-separated task ids to use (memory probe)")
    ap.add_argument("--max-steps", type=int, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--seed", type=int, default=624)
    cfg = ap.parse_args()

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = device()
    cfg.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg.base)

    data, skipped = [], []
    for ex in (json.loads(l) for l in open(cfg.data, encoding="utf-8") if l.strip()):
        if cfg.tasks and ex["task"] not in cfg.tasks.split(","):
            continue
        ids, target = encode(tok, ex)
        if len(ids) > cfg.max_len or not any(target):
            skipped.append((ex["task"], len(ids)))
            continue
        data.append((ex["task"], ids, target))
    if cfg.limit:
        data = data[:cfg.limit]
    n_tgt = sum(sum(t) for _, _, t in data)
    print(f"{len(data)} sessions, {sum(len(i) for _, i, _ in data):,} tokens, {n_tgt:,} target tokens; "
          f"skipped (> {cfg.max_len}): {skipped or 'none'}; device {dev}")

    model = AutoModelForCausalLM.from_pretrained(cfg.base, torch_dtype=torch.bfloat16, attn_implementation="chunked")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.to(dev)
    model.print_trainable_parameters()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    total = math.ceil(len(data) * cfg.epochs / cfg.grad_accum)
    if cfg.max_steps:
        total = min(total, cfg.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    (cfg.out / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(cfg).items()},
                                                     "sessions": len(data), "target_tokens": n_tgt,
                                                     "optimizer_steps": total, "skipped": skipped,
                                                     "torch": torch.__version__, "device": str(dev)}, indent=1))

    log = open(cfg.out / "train_log.jsonl", "w", encoding="utf-8")
    order, step, micro, t0 = [], 0, 0, time.time()
    acc_loss = acc_tok = 0.0
    while step < total:
        if not order:
            order = random.sample(range(len(data)), len(data))
        task, ids, target = data[order.pop()]
        loss, n = loss_on(model, ids, target, dev)
        (loss * n).backward()                          # token-weighted across the accumulated sessions
        acc_loss += loss.item() * n
        acc_tok += n
        micro += 1
        if micro % cfg.grad_accum == 0:
            for p in params:
                if p.grad is not None:
                    p.grad /= acc_tok
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            sync(dev)
            rec = {"step": step, "loss": round(acc_loss / acc_tok, 4), "target_tokens": int(acc_tok),
                   "grad_norm": round(gn, 3), "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1),
                   "peak_mem_gib": round(peak_mem_gib(dev), 2), "last_task": task, "last_len": len(ids)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            acc_loss = acc_tok = 0.0
    model.save_pretrained(cfg.out / "adapter")
    print(f"saved {cfg.out / 'adapter'} after {step} optimizer steps, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
