#!/usr/bin/env bash
# llama-bench runner for the Pi 5: env capture -> cooldown -> power-logged bench -> energy summary.
#
#   pi/run_llama_bench.sh -m ~/models/Qwen3-1.7B-BF16.gguf --tag baseline
#   pi/run_llama_bench.sh -m a.gguf -m b.gguf --depths 0,4096,8192,16384 -r 3 --tag quant-sweep
#   pi/run_llama_bench.sh -m a.gguf --tag fa-on -- -fa on        # args after -- go to llama-bench
#
# Output: results/bench/<tag>_<timestamp>/
#   env.json                check_setup.py report (llama.cpp commit, build flags, governor, storage, ...)
#   manifest.json           exact command lines, model files, start/end times, peak RSS
#   bench_<model>.jsonl     llama-bench -o jsonl (one line per test: pp/tg x depth)
#   bench_<model>.log       llama-bench stderr
#   power_<model>.jsonl     power_logger samples for that model's run
#   energy.jsonl            energy/thermal summary per model window
#
# Note: the energy window covers model load + depth fills + all reps, so it gives mean power and
# thermal state for the run, not energy per token. Per-session energy comes from the harness.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

LLAMA_DIR="${LLAMA_DIR:-$ROOT/llama.cpp}"
BENCH="${LLAMA_BENCH:-$LLAMA_DIR/build/bin/llama-bench}"
MODELS=()
TAG="bench"
DEPTHS="0,4096,8192,15360"     # >=3 context lengths; max depth + 512 prompt stays inside the 16k baseline cache
N_PROMPT=512
N_GEN=128
THREADS=4
REPS=3
CTK=f16
CTV=f16
COOL_C=50                      # wait until SoC is below this before each model
COOL_TIMEOUT=600
INTERVAL=0.2
DROP_CACHES=0                  # 1 = drop page cache before each model (cold load from storage)
FORCE=0
POWER=1
EXTRA=()

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; cat <<EOF

Options:
  -m PATH            model GGUF (repeatable)                     [required]
  --tag NAME         run label                                   [$TAG]
  --depths LIST      context depths, comma separated             [$DEPTHS]
  -p N / -n N        prompt / generation tokens per test         [$N_PROMPT / $N_GEN]
  -t N               threads                                     [$THREADS]
  -r N               repetitions                                 [$REPS]
  --ctk T / --ctv T  KV cache types                              [$CTK / $CTV]
  --cool C           cooldown target temperature, C              [$COOL_C]
  --drop-caches      drop page cache before each model (needs sudo)
  --no-power         don't run the power logger
  --force            run even if check_setup.py reports FAIL
  --bench PATH       llama-bench binary                          [$BENCH]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m) MODELS+=("$2"); shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --depths) DEPTHS="$2"; shift 2 ;;
    -p) N_PROMPT="$2"; shift 2 ;;
    -n) N_GEN="$2"; shift 2 ;;
    -t) THREADS="$2"; shift 2 ;;
    -r) REPS="$2"; shift 2 ;;
    --ctk) CTK="$2"; shift 2 ;;
    --ctv) CTV="$2"; shift 2 ;;
    --cool) COOL_C="$2"; shift 2 ;;
    --drop-caches) DROP_CACHES=1; shift ;;
    --no-power) POWER=0; shift ;;
    --force) FORCE=1; shift ;;
    --bench) BENCH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

[[ ${#MODELS[@]} -gt 0 ]] || { echo "need at least one -m MODEL" >&2; exit 2; }
[[ -x "$BENCH" ]] || { echo "llama-bench not found at $BENCH (set LLAMA_BENCH or --bench)" >&2; exit 2; }

OUT="$ROOT/results/bench/${TAG}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "== output: $OUT"

# --- 1. environment + sanity gate -------------------------------------------------------------
if ! python3 "$HERE/check_setup.py" --json "$OUT/env.json" \
      --models-dir "$(dirname "${MODELS[0]}")" --llama-dir "$LLAMA_DIR" --fix-governor; then
  if [[ $FORCE -eq 1 ]]; then
    echo "!! check_setup.py reported FAIL; continuing because of --force (results will be flagged)"
    touch "$OUT/FORCED"
  else
    echo "!! check_setup.py reported FAIL; fix it or pass --force" >&2
    exit 1
  fi
fi
"$BENCH" --version > "$OUT/llama_bench_version.txt" 2>&1 || true

TIME_BIN=""
[[ -x /usr/bin/time ]] && TIME_BIN=/usr/bin/time   # 'sudo apt install time' for peak RSS

temp_c() { awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp; }

cooldown() {
  local waited=0
  while awk -v t="$(temp_c)" -v c="$COOL_C" 'BEGIN{exit !(t > c)}'; do
    if (( waited >= COOL_TIMEOUT )); then
      echo "   cooldown timeout at $(temp_c) C, continuing (flagged in manifest)"; return 1
    fi
    sleep 5; waited=$((waited + 5))
  done
  echo "   temp $(temp_c) C after ${waited}s cooldown"
}

LOGGER_PID=""
stop_logger() {
  if [[ -n "$LOGGER_PID" ]]; then kill -TERM "$LOGGER_PID" 2>/dev/null || true; wait "$LOGGER_PID" 2>/dev/null || true; LOGGER_PID=""; fi
}
trap stop_logger EXIT
trap 'stop_logger; exit 130' INT TERM

: > "$OUT/windows.jsonl"
: > "$OUT/energy.jsonl"
MANIFEST_RUNS=()

# --- 2. per-model runs ------------------------------------------------------------------------
for MODEL in "${MODELS[@]}"; do
  NAME="$(basename "$MODEL" .gguf)"
  echo "== $NAME"

  cool_ok=true; cooldown || cool_ok=false
  # sudo -n: fail instead of prompting, so an unattended (tmux) run never blocks on a password.
  if [[ $DROP_CACHES -eq 1 ]]; then
    sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null || echo "WARN: drop_caches failed (sudo -n); page cache NOT dropped" >&2
  fi

  CMD=("$BENCH" -m "$MODEL" -p "$N_PROMPT" -n "$N_GEN" -d "$DEPTHS" -t "$THREADS" -r "$REPS"
       -ctk "$CTK" -ctv "$CTV" -o jsonl "${EXTRA[@]}")
  echo "   ${CMD[*]}"

  if [[ $POWER -eq 1 ]]; then
    python3 "$HERE/power_logger.py" log --out "$OUT/power_${NAME}.jsonl" --interval "$INTERVAL" &
    LOGGER_PID=$!
    sleep 2   # a little idle lead-in so the window edge interpolates cleanly
  fi

  T0=$(date +%s.%N); TEMP0=$(temp_c)
  rc=0
  if [[ -n "$TIME_BIN" ]]; then
    "$TIME_BIN" -v -o "$OUT/time_${NAME}.txt" "${CMD[@]}" > "$OUT/bench_${NAME}.jsonl" 2> "$OUT/bench_${NAME}.log" || rc=$?
  else
    "${CMD[@]}" > "$OUT/bench_${NAME}.jsonl" 2> "$OUT/bench_${NAME}.log" || rc=$?
  fi
  T1=$(date +%s.%N); TEMP1=$(temp_c)
  THR=$(vcgencmd get_throttled | cut -d= -f2)

  if [[ $POWER -eq 1 ]]; then sleep 1; stop_logger; fi
  [[ $rc -eq 0 ]] || echo "!! llama-bench exited $rc, see $OUT/bench_${NAME}.log"

  PEAK_RSS_KB=null
  [[ -f "$OUT/time_${NAME}.txt" ]] && PEAK_RSS_KB=$(awk -F': ' '/Maximum resident/{print $2}' "$OUT/time_${NAME}.txt")

  echo "{\"label\": \"$NAME\", \"t_start\": $T0, \"t_end\": $T1}" >> "$OUT/windows.jsonl"
  if [[ $POWER -eq 1 ]]; then
    python3 "$HERE/power_logger.py" integrate "$OUT/power_${NAME}.jsonl" --label "$NAME" \
      --start "$T0" --end "$T1" | tee -a "$OUT/energy.jsonl"
  fi

  MANIFEST_RUNS+=("$(python3 - "$MODEL" "$rc" "$T0" "$T1" "$TEMP0" "$TEMP1" "$THR" "$PEAK_RSS_KB" "$cool_ok" "${CMD[@]}" <<'PY'
import json, os, sys
model, rc, t0, t1, temp0, temp1, thr, rss, cool_ok, *cmd = sys.argv[1:]
st = os.stat(model)
print(json.dumps({
    "model": os.path.abspath(model), "model_bytes": st.st_size, "model_mtime": int(st.st_mtime),
    "exit_code": int(rc), "t_start": float(t0), "t_end": float(t1), "wall_s": round(float(t1) - float(t0), 2),
    "temp_start_c": float(temp0), "temp_end_c": float(temp1), "throttled_after": thr,
    "throttle_flag": thr != "0x0", "cooldown_ok": cool_ok == "true",
    "peak_rss_kb": None if rss == "null" else int(rss), "cmd": cmd,
}))
PY
)")
  [[ "$THR" == "0x0" ]] || echo "!! get_throttled=$THR after $NAME -- run is flagged"
done

# --- 3. manifest + summary --------------------------------------------------------------------
printf '%s\n' "${MANIFEST_RUNS[@]}" | python3 -c '
import json, sys
runs = [json.loads(l) for l in sys.stdin if l.strip()]
json.dump({"tag": sys.argv[1], "forced": sys.argv[2] == "1", "runs": runs}, open(sys.argv[3], "w"), indent=2)
' "$TAG" "$( [[ -f "$OUT/FORCED" ]] && echo 1 || echo 0 )" "$OUT/manifest.json"

python3 - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]
print(f"\n{'model':38} {'test':>8} {'depth':>6} {'tok/s':>9} {'+-':>7}")
for path in sorted(glob.glob(os.path.join(out, "bench_*.jsonl"))):
    for line in open(path):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        test = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
        name = os.path.basename(r["model_filename"]).removesuffix(".gguf")
        print(f"{name[:38]:38} {test:>8} {r['n_depth']:>6} {r['avg_ts']:>9.2f} {r['stddev_ts']:>7.2f}")
PY
echo "== done: $OUT"
