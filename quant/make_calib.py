#!/usr/bin/env python3
"""Calibration texts for llama-imatrix (S7): our own traces vs generic text, same token budget.

own:     the full prompt chains of dev-split sessions (distill/build_dataset.py --all-turns output: system prompt
         with the 30 tool schemas, user turns, tool calls, compacted tool outputs, answers). Dev only: no test task.
generic: wikitext-2-raw train (local Hugging Face cache), cut to the same number of tokens.

  py -3 -m quant.make_calib --own distill/data/calib-dev-chains.jsonl --tokenizer hf/Qwen3-1.7B \
      --out-own quant/calib-own.txt --out-generic quant/calib-generic.txt
"""
import argparse
import glob
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

WIKI = os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/"
                          "train-00000-of-00001.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--own", type=Path, nargs="+", required=True, help="jsonl files with a 'text' field per session")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-own", type=Path, required=True)
    ap.add_argument("--out-generic", type=Path, required=True)
    cfg = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)

    seen, own = set(), []
    for p in cfg.own:
        for l in open(p, encoding="utf-8"):
            ex = json.loads(l)
            if ex["text"] not in seen:
                seen.add(ex["text"])
                own.append(ex["text"])
    own_text = "\n\n".join(own)
    n_own = len(tok(own_text, add_special_tokens=False)["input_ids"])

    lines = [t for t in pq.read_table(glob.glob(WIKI)[0]).column("text").to_pylist() if t.strip()]
    out, n = [], 0
    for t in lines:
        k = len(tok(t, add_special_tokens=False)["input_ids"])
        if n + k > n_own:
            break
        out.append(t)
        n += k
    cfg.out_own.parent.mkdir(parents=True, exist_ok=True)
    cfg.out_own.write_text(own_text, encoding="utf-8")
    cfg.out_generic.write_text("".join(out), encoding="utf-8")
    print(f"own: {len(own)} sessions, {n_own:,} tokens -> {cfg.out_own}; generic: {n:,} tokens -> {cfg.out_generic}")


if __name__ == "__main__":
    main()
