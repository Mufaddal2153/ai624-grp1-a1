#!/usr/bin/env bash
# S7 host accuracy chain (Arc GPU, Vulkan build), same settings as the S5b host twin.
set -u
cd "$(dirname "$0")/.."
ev() {  # <tag> <model>
  py -3 -m harness.run --split test --tag "$1" --server-bin external/llama-win-vulkan/llama-server.exe \
    --model "$2" --ctx 16384 --threads 4 --port 8086 --server-args "--cache-ram 0 -ngl 99" \
    --cache-prompt --append-prompt --compact-outputs --compact-lists 32 --cold-task-start
}
ev s7-q4km-plain-test-host quant/Qwen3-1.7B-Q4_K_M-plain.gguf
until grep -q "Final estimate" quant/imatrix-base-generic.log; do sleep 60; done
for k in own generic; do
  external/llama-win-vulkan/llama-quantize.exe --imatrix quant/imatrix-base-$k.gguf models/Qwen3-1.7B-F16.gguf \
    quant/Qwen3-1.7B-Q4_K_M-imat-$k.gguf Q4_K_M 8 > quant/q4km-imat-$k.log 2>&1; echo "quantize $k exit $?"
done
for k in own generic; do ev s7-q4km-imat-$k-test-host quant/Qwen3-1.7B-Q4_K_M-imat-$k.gguf; done
echo S7_HOST_DONE
