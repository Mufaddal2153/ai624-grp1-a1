#!/usr/bin/env bash
# Night 1 (2026-12-16/17): Pi harness runs for S4 (3 threads), S4b (flash attention off), S5a, S5b.
# Each step is applied on top of the last kept one; the two runtime decisions are made by
# pi/night1_decide.py with rules fixed before the runs (see that file). Accuracy decisions for S5a/S5b were
# made on the host test split; these runs give their Pi latency / energy / memory.
#
#   tmux new -s n1 'bash pi/night1.sh 2>&1 | tee -a results/night1.log'
#
# Same settings as the S2a Pi run (q8-cache-append_p2) unless stated: Q8_0, 16k, cache + append-only prompts,
# --cache-ram 0, warm server across tasks (no --cold-task-start, as S0-S2a), --power. Re-running the script
# resumes: each run has a fixed --out dir and finished tasks are skipped.
set -u
cd ~/ai624-grp1-a1
M=models/Qwen3-1.7B-Q8_0.gguf
PI5=multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_113,multi_turn_long_context_120,multi_turn_long_context_130
# S5a/S5b also run two custom test tasks (01 early-detail, 03) after the 5 Pi tasks: S5b's main effect is on them.
CUSTOM=custom_long_context_01,custom_long_context_03

echo "NIGHT1 START $(date)  $(vcgencmd get_throttled)"
for g in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
  [[ "$(cat "$g")" == performance ]] || { echo "ABORT: $g is $(cat "$g"), not performance (needs sudo; set it by hand)"; exit 1; }
done
pgrep -x llama-bench >/dev/null && { echo "ABORT: llama-bench is still running (Night 0?)"; exit 1; }
pgrep -x llama-server >/dev/null && { echo "ABORT: a llama-server is already running"; exit 1; }

temp() { awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp; }
cool() {  # wait for <= 50 C, at most 10 min
  local w=0
  while awk -v t="$(temp)" 'BEGIN{exit !(t > 50)}' && (( w < 600 )); do sleep 10; w=$((w + 10)); done
  echo "   temp $(temp) C after ${w}s cooldown"
}
run() {  # run <out dir name> <threads> <server args> <split> [harness args...]
  local out=$1 t=$2 sargs=$3 split=$4; shift 4
  cool
  echo "== $(date +%T) $out  threads=$t  server-args='$sargs'  $*"
  python3 -m harness.run --split "$split" --out "results/runs/$out" --tag "$out" --power \
    --server-bin llama.cpp/build/bin/llama-server --model "$M" --ctx 16384 --threads "$t" \
    --cache-prompt --append-prompt --server-args "$sargs" "$@"
  echo "   $(date +%T) $out done  $(vcgencmd get_throttled)"
}

# S4: S2a + 3 threads
run s4-t3_n1 3 "--cache-ram 0" "$PI5"
THR=$(python3 pi/night1_decide.py threads q8-cache-append_p2 s4-t3_n1)
BASE=$([[ $THR == 3 ]] && echo s4-t3_n1 || echo q8-cache-append_p2)
echo "DECISION threads=$THR (S4b compared against $BASE)"

# S4b: last kept + flash attention off
run s4b-fa0_n1 "$THR" "--cache-ram 0 -fa off" "$PI5"
FA=$(python3 pi/night1_decide.py fa "$BASE" s4b-fa0_n1)
FAARG=$([[ $FA == off ]] && echo "-fa off" || echo "")
echo "DECISION flash-attn=$FA"

# S5a, S5b on top of the kept runtime settings
run s5a_n1 "$THR" "--cache-ram 0 $FAARG" "$PI5,$CUSTOM" --compact-outputs
run s5b32_n1 "$THR" "--cache-ram 0 $FAARG" "$PI5,$CUSTOM" --compact-outputs --compact-lists 32

echo "NIGHT1 DONE $(date)  threads=$THR flash-attn=$FA  $(vcgencmd get_throttled)"
