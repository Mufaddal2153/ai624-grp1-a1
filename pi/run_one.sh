#!/usr/bin/env bash
# One Pi harness run with the Night 1 conventions (performance governor, no other llama process, cool-down to
# <= 50 C, --power, 16k, prompt cache + append-only prompts, --cache-ram 0, resumable --out dir).
# Used for the overnight steps after S5b (S8 KV type, S9 LoRA, S7 weight formats, final stack).
#
#   tmux new -d -s s8 'bash pi/run_one.sh s8-ctkq8_n2 models/Qwen3-1.7B-Q8_0.gguf "--cache-ram 0 -fa off -ctk q8_0" \
#       multi_turn_long_context_101,...,custom_long_context_03 --compact-outputs --compact-lists 32 \
#       2>&1 | tee -a results/night2.log'
#
# Args: <out dir name> <model> <server args> <split> [extra harness args...]. Threads: 3 (S4).
set -u
cd ~/ai624-grp1-a1
out=$1 model=$2 sargs=$3 split=$4; shift 4

for g in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
  [[ "$(cat "$g")" == performance ]] || { echo "ABORT: $g is $(cat "$g"), not performance"; exit 1; }
done
pgrep -x llama-bench >/dev/null && { echo "ABORT: llama-bench is running"; exit 1; }
pgrep -x llama-server >/dev/null && { echo "ABORT: a llama-server is already running"; exit 1; }

temp() { awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp; }
w=0
while awk -v t="$(temp)" 'BEGIN{exit !(t > 50)}' && (( w < 600 )); do sleep 10; w=$((w + 10)); done
echo "== $(date +%T) $out  model=$model  server-args='$sargs'  $*  (temp $(temp) C after ${w}s, $(vcgencmd get_throttled))"
python3 -m harness.run --split "$split" --out "results/runs/$out" --tag "$out" --power \
  --server-bin llama.cpp/build/bin/llama-server --model "$model" --ctx 16384 --threads 3 \
  --cache-prompt --append-prompt --server-args "$sargs" "$@"
echo "   $(date +%T) $out done  $(vcgencmd get_throttled)"
