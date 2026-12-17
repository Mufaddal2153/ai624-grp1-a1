#!/usr/bin/env python3
"""Merge a LoRA adapter into Qwen3-1.7B and convert it to GGUF (S9), so the Pi runs it like any other model.

Steps (each recorded in <out>/merge_log.json for the lineage's "exact change"):
  1. load the HF base in BF16, apply the adapter, merge_and_unload, save to <out>/merged
  2. llama.cpp/convert_hf_to_gguf.py <out>/merged --outtype f16      (same command as Qwen3-1.7B-F16.gguf)
  3. llama-quantize <f16> <out GGUF> <type>                          (same as Qwen3-1.7B-Q8_0.gguf; add an
     imatrix with --imatrix if the kept S7 format uses one)

  <venv-xpu>/python -m distill.merge_to_gguf --base hf/Qwen3-1.7B --adapter distill/runs/lora-r16/adapter \
      --out distill/runs/lora-r16 --name Qwen3-1.7B-lora-r16 --type Q8_0
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True, help="GGUF file stem, e.g. Qwen3-1.7B-lora-r16")
    ap.add_argument("--type", default="Q8_0", help="llama-quantize type of the final file")
    ap.add_argument("--imatrix", help="imatrix file for llama-quantize (if the kept format uses one)")
    ap.add_argument("--quantize-bin", default=str(ROOT / "external/llama-win-vulkan/llama-quantize.exe"))
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    cfg = ap.parse_args()

    merged = cfg.out / "merged"
    model = AutoModelForCausalLM.from_pretrained(cfg.base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, cfg.adapter).merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True)
    # The original checkpoint stores lm_head.weight (bit-identical to embed_tokens, tie_word_embeddings=true), so
    # our base GGUFs have a separate output.weight tensor. save_pretrained drops the tied copy, which would give a
    # GGUF without output.weight (330 MB smaller at Q8_0, different memory layout on the Pi). Write it back so the
    # LoRA GGUF has exactly the base layout and the comparison is weights only. LoRA does not touch either matrix.
    from safetensors.torch import load_file, save_file
    st = merged / "model.safetensors"
    tensors = load_file(st)
    if "lm_head.weight" not in tensors:
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone()
        save_file(tensors, st, metadata={"format": "pt"})
    AutoTokenizer.from_pretrained(cfg.base).save_pretrained(merged)
    # convert_hf_to_gguf reads the chat template from the tokenizer files, so copy the base's untouched config
    # files as well (generation_config.json etc.), in case save_pretrained rewrote any of them.
    for f in Path(cfg.base).glob("*.json"):
        if f.name not in ("config.json", "model.safetensors.index.json") and not (merged / f.name).exists():
            (merged / f.name).write_bytes(f.read_bytes())

    f16 = cfg.models_dir / f"{cfg.name}-F16.gguf"
    final = cfg.models_dir / f"{cfg.name}-{cfg.type}.gguf"
    conv = [sys.executable, str(ROOT / "llama.cpp/convert_hf_to_gguf.py"), str(merged), "--outtype", "f16",
            "--outfile", str(f16)]
    quant = [cfg.quantize_bin] + (["--imatrix", cfg.imatrix] if cfg.imatrix else []) + [str(f16), str(final), cfg.type]
    for cmd in (conv, quant):
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    log = {"base": cfg.base, "adapter": cfg.adapter, "convert_cmd": conv, "quantize_cmd": quant,
           "f16": str(f16), "f16_sha256": sha256(f16), "final": str(final), "final_sha256": sha256(final),
           "final_bytes": final.stat().st_size}
    (cfg.out / "merge_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
