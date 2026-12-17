#!/usr/bin/env bash
# Harness category, laptop runs (Arc GPU, Vulkan build). Same server and client flags as the S11 host run;
# only the H flags change. Usage: harness/run_h_host.sh <tag> <split> <port> [extra harness flags...]
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$1; split=$2; port=$3; shift 3
py -3 -m harness.run --split "$split" --tag "$tag" \
  --server-bin external/llama-win-vulkan/llama-server.exe --model models/Qwen3-1.7B-Q8_0.gguf --port "$port" \
  --server-args "--cache-ram 0 -ngl 99 --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8" \
  --cache-prompt --append-prompt --compact-outputs --compact-lists 32 --cold-task-start --answer-cap 48 "$@"
