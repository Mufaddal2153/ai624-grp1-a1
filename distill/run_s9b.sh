#!/usr/bin/env bash
# S9b (pre-registered in results/overnight_preregistration.md): S9 with 1 epoch, then merge and host test.
set -eu
cd "$(dirname "$0")/.."
PY="/c/Users/msbasit/Documents/Codex/2026-10-20/complete-this-assignment-end-to-end/work/venv-xpu/Scripts/python.exe"
"$PY" -m distill.train_lora --base hf/Qwen3-1.7B --data distill/data/teacher-8b-dev.jsonl \
  --out distill/runs/lora-r16-e1 --epochs 1 > distill/runs/lora-r16-e1.out 2>&1
echo "train exit $?"
mkdir -p distill/runs/lora-r16-e1 && mv distill/runs/lora-r16-e1.out distill/runs/lora-r16-e1/train.out
"$PY" -m distill.merge_to_gguf --base hf/Qwen3-1.7B --adapter distill/runs/lora-r16-e1/adapter \
  --out distill/runs/lora-r16-e1 --name Qwen3-1.7B-lora-r16-e1 > distill/runs/lora-r16-e1/merge.out 2>&1
echo "merge exit $?"
py -3 -m harness.run --split test --tag s9b-lora-r16-e1-test-host --server-bin external/llama-win-vulkan/llama-server.exe \
  --model models/Qwen3-1.7B-lora-r16-e1-Q8_0.gguf --ctx 16384 --threads 4 --port 8087 --server-args "--cache-ram 0 -ngl 99" \
  --cache-prompt --append-prompt --compact-outputs --compact-lists 32 --cold-task-start
echo S9B_DONE
