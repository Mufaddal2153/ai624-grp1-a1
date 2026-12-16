#!/usr/bin/env bash
# Night 0 (2026-12-16): microbenchmarks for S4 (threads / pinning) and S8 groundwork (flash attention,
# KV-cache types vs depth), plus a re-run of STREAM with an optimized build.
#
# No full test-split harness run here: Pi and host already agree on per-turn correctness and errors in
# 30/30 task pairs across 7 configs (BF16 ... Q8_0+append), so the accuracy spot check is covered.
#
# Run from the repo root inside tmux:
#   tmux new -d -s n0 'bash pi/night0.sh 2>&1 | tee results/night0.log'
# Before launching: governor must be 'performance' and get_throttled must be 0x0. Expected ~4 h.
set -u
cd ~/ai624-grp1-a1
M=models/Qwen3-1.7B-Q8_0.gguf
echo "NIGHT0 START $(date)  governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)  $(vcgencmd get_throttled)"
# Nothing here may need a password (it would hang unattended). The governor needs sudo, so check, don't set.
for g in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
  [[ "$(cat "$g")" == performance ]] || { echo "ABORT: $g is $(cat "$g"); run: echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"; exit 1; }
done

python3 pi/check_setup.py --models-dir models --llama-dir llama.cpp || echo "WARN: check_setup reported a FAIL"

# 0) STREAM, optimized build (Milestone 1 measured 8.5 GB/s, but Q8_0/F16 decode implies ~13 GB/s).  ~5 min
#    3 arrays x 100M doubles = 2.4 GB, far above the 2 MB L3, so caches cannot inflate the result.
SD=results/bench/stream-opt_$(date +%Y%m%d_%H%M%S); mkdir -p "$SD"
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=100000000 -DNTIMES=20 ~/stream/stream.c -o ~/stream/stream_opt \
  && echo "gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=100000000 -DNTIMES=20 stream.c ($(gcc --version | head -1))" > "$SD/build.txt"
for t in 1 4; do
  OMP_NUM_THREADS=$t OMP_PROC_BIND=spread ~/stream/stream_opt > "$SD/stream_t$t.txt" 2>&1
  echo "STREAM t=$t: $(grep -E '^(Copy|Triad)' "$SD/stream_t$t.txt" | awk '{printf "%s %s MB/s  ", $1, $2}')  $(vcgencmd get_throttled)"
done

# 1) Threads and core pinning (S4).  ~1 h
#    a) pp/tg at depth 0 and 4096.  The energy window of these runs includes depth fills (prefill),
#       so it gives mean power, not decode J/token.
for t in 1 2 3 4; do
  pi/run_llama_bench.sh -m $M --tag thr-t$t -t $t --depths 0,4096 -r 2
done
taskset -c 1-3 pi/run_llama_bench.sh -m $M --tag thr-t3-pin123 -t 3 --depths 0,4096 -r 2
#    b) decode-only runs (no prompt test, depth 0): the energy window is ~all decode, so
#       mean W / tg tok/s = decode J/token, which is what the S4 keep rule uses.
for t in 1 2 3 4; do
  pi/run_llama_bench.sh -m $M --tag thr-dec-t$t -t $t --depths 0 -p 0 -n 256 -r 3
done
taskset -c 1-3 pi/run_llama_bench.sh -m $M --tag thr-dec-t3-pin123 -t 3 --depths 0 -p 0 -n 256 -r 3

# 2) Flash attention and KV-cache types vs depth (S8 groundwork).  ~2-2.5 h
#    15360 (not 16384) so depth + 512-token prompt stays inside the 16k context the harness uses.
pi/run_llama_bench.sh -m $M --tag kv-fa0-f16  --depths 0,8192,15360 -r 1 -- -fa off
pi/run_llama_bench.sh -m $M --tag kv-fa1-f16  --depths 0,8192,15360 -r 1 -- -fa on
pi/run_llama_bench.sh -m $M --tag kv-fa1-q8q8 --depths 0,8192,15360 -r 1 --ctk q8_0 --ctv q8_0 -- -fa on
pi/run_llama_bench.sh -m $M --tag kv-fa1-q8q4 --depths 0,8192,15360 -r 1 --ctk q8_0 --ctv q4_0 -- -fa on
#    32k operating point (custom tasks under Story X): f16 KV vs q8/q8 KV at depth 28672.
pi/run_llama_bench.sh -m $M --tag kv-fa1-f16-32k  --depths 28672 -r 1 -- -fa on
pi/run_llama_bench.sh -m $M --tag kv-fa1-q8q8-32k --depths 28672 -r 1 --ctk q8_0 --ctv q8_0 -- -fa on

echo "NIGHT0 DONE $(date)  $(vcgencmd get_throttled)"
