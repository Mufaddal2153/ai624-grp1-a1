# AGENT_ROADMAP.md: final lineage steps for AI624 A1 (16–17 Dec 2026)

You are a coding agent working in the repo `ai624-grp1-a1`. Read `CLAUDE.md` and `docs/A1_spec.txt` first.
If anything here contradicts the spec, the spec wins: stop and tell the user.
The user (Sami) owns the Raspberry Pi and has to defend every step in a viva. **For each phase, write a short "why"
note into `results/lineage.md`.** A result without its motivation and explanation earns no marks.

---

## 0. Ground rules (apply to every phase)

**Machines**
- Laptop (Windows) = where you run: code, quantization, accuracy (host) runs. Repo at `C:\Dev\Personal\ai624-grp1-a1`.
  Host llama.cpp binaries: `external/llama-win/`.
- Pi 5 = measurement box, reached with `ssh pi`. Repo at `~/ai624-grp1-a1` (`/home/ai624-grp1/ai624-grp1-a1`),
  models in `~/ai624-grp1-a1/models/`, binaries in `llama.cpp/build/bin/`.
- Pinned llama.cpp: `b12032-dde879bc4`. Every GGUF you make must come from tools built at this commit. Check it with
  `llama-cli --version` or the equivalent before quantizing. If the host binaries are a different build, stop and ask.

**Measurement hygiene (on the Pi)**
- Launch every Pi job inside `tmux` with output tee'd to a log. Never run builds, conversions, Python analysis or
  anything heavy on the Pi while a measurement is running. While a job runs, check progress at most every 10 minutes
  with a light command (`ssh pi tail -n 3 <log>`).
- Before each Pi job: `vcgencmd get_throttled` must be `0x0`. If any result reports throttling, mark it invalid and
  rerun it. Never put a throttled number in the lineage.
- Use `--power` on every harness run on the Pi.

**Data discipline (viva-critical)**
- Design and debug only on the **dev** split (`--split dev`). The **test** split is for measurement only.
  Never change code because of how a specific test task behaved.
- Don't edit numbers in `results/lineage.md` by hand. Extend `analysis/lineage.py` so it generates them.
- Every step is applied **on top of the last kept step**. A discarded step stays in the table with its reason.
- Report call validity and session success separately, and always report per-turn accuracy as well: at 15 tasks,
  ±1 session is noise.

**Git**
- Work on the branch `final-lineage`. Commit after each phase with a clear message. **Do not push**: the user pushes.
- Don't commit models (`*.gguf`, `*.dat`, `*.kld`) or large logs that `.gitignore` excludes.

**Stop and ask the user when:**
- a command fails twice for the same reason,
- a result contradicts an expectation stated in this file (say what you expected and what you saw),
- a phase would take more than 1.5× its time estimate,
- a keep/discard decision is borderline under the rules given here.

**Fixed run settings** (unless a phase says otherwise): `--ctx 16384 --threads 4 --cache-prompt --append-prompt
--server-args "--cache-ram 0"`, temperature 0, seed 624.

**Task sets**
- `PI9` (Pi lineage set) = `multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_113,multi_turn_long_context_120,multi_turn_long_context_130,custom_long_context_01,custom_long_context_02,custom_long_context_03,custom_long_context_04`
  (the 5 BFCL tasks used in the existing Pi lineage + the 4 custom test tasks; check in `tasks/custom_tasks.jsonl`
  which two are early-detail tasks and record that).
- `TEST` = `--split test` (11 BFCL + 4 custom). `DEV` = `--split dev`.

---

## Phase 1: Overnight Pi queue (Night 0): status check or launch  ⏱ 10 min of your time, ~6 h on the Pi

1. Look in the Pi's `results/` for `night0.log`, a `results/runs/s2a-q8-fulltest_*` folder and the
   `results/bench/thr-*` / `kv-*` folders.
   - **Already finished** → go to Phase 2.
   - **Still running** → do not touch the Pi. Do Phases 3–4 on the laptop in the meantime.
   - **Not started** → continue below.
2. Create `pi/night0.sh` (contents in Appendix B), commit it, and pull it on the Pi.
3. Smoke test (1 minute) on the Pi:
   `llama.cpp/build/bin/llama-bench -m models/Qwen3-1.7B-Q8_0.gguf -p 32 -n 8 -r 1 -fa 1 -ctk q8_0 -ctv q4_0`.
   If `-fa 1` is rejected, change every `-fa 0/1` in the script to `-fa off/on`.
4. Launch: `ssh pi "cd ~/ai624-grp1-a1 && tmux new -d -s n0 'bash pi/night0.sh 2>&1 | tee results/night0.log'"`.

**Done when:** `results/night0.log` ends with `NIGHT0 DONE` and every bench `manifest.json` reports `get_throttled` = 0x0.

---

## Phase 2: Fold in results that already exist (S2a, S4)  ⏱ 45 min

1. **S2a (append-only prompts)** has already been measured: Pi run `results/runs/q8-cache-append_p2`, host run
   `results/runs/q8-cache-append-host_p2`. Add it to `analysis/lineage.py` as a step on top of S3 (Q8_0),
   and say explicitly in the note that it was measured on top of S3.
   - Expected (verify, don't copy): Pi prefix reuse on all 20 non-first steps, prompt tokens processed 11,918 → 10,046.
   - The Pi wall time went *up* (task 113 took 574 s). Find out why from `steps.jsonl` (route change? more generated
     tokens?) and explain it in the note. Remember that S2a keeps the empty think block in history, so the model's input differs.
2. Add the `s2a-q8-fulltest` run from Night 0 as a **coverage row**: the full test split on the Pi for the current best config.
   Compare its per-task results with the host run `q8-cache-append-host_p2`: do Pi and host agree? (This is the spot check the spec requires.)
3. **S4 (threads and pinning, required Task 4):** from `results/bench/thr-*`, make a table of pp/tg tok/s, mean W and
   J/token for t=1,2,3,4 and for t3 pinned to cores 1–3.
   - Rule: keep the setting with the lowest **decode J/token** if its tg tok/s is within 5% of the fastest. Otherwise keep the fastest.
   - If the kept setting is not `-t 4`, from now on pass `--threads N` (plus `taskset -c 1-3` around the harness if pinned).
4. Fill the two TODOs in `lineage.md` (the exact F16 conversion and Q8_0 quantization commands; check the GGUF
   metadata or the shell history on the Pi and laptop. If you can't find them, write the command that reproduces the same file and say so).

**Done when:** `python analysis/lineage.py` regenerates the tables with S2a, the coverage row and S4. Commit.

---

## Phase 3: Tool-output compaction: S5 (required Task 7)  ⏱ 2–3 h  ← highest-value step

**Motivation (cite these in the note):** one `get_stock_info` output = 31,665 tokens (2,000-element numeric arrays
`MA(5)`, `MA(20)`); 28 of 33 tasks need it; 10 of 15 test sessions end in context overflow; only 3 of 15 test tasks
fit 16k even with a perfect history (oracle gap analysis).

1. Create `harness/compact.py` exactly as in Appendix A. The rule is generic: **any list of more than 8 numbers →
   summary {n, first 3, last 3, min, max, mean}**. Never add per-tool or per-task rules.
2. `harness/run.py`: add the flag `--compact-outputs`. In the step loop, where the tool output is appended
   (`messages.append({"role": "tool", "content": content})`), use `compact(content)` when the flag is on.
   Log the original length and the compacted length per call in `steps.jsonl` (new fields `tool_chars_raw`,
   `tool_chars_shown`). Do not change backend execution or scoring.
3. `harness/oracle.py`: the same flag, applied where the oracle appends tool outputs.
4. `python -m harness.selftest` must still pass all 41 tasks.
5. Sanity check on **DEV** on the host: one free run with `--compact-outputs`. Check that no step errors out and that
   `tool_chars_shown` is much smaller for `get_stock_info`.
6. **Key evidence (host):** `python -m harness.oracle --split test --sizes-only --compact-outputs` (with a host
   llama-server via `--url`). Then run `analysis/gap.py` and compare with the old oracle run
   `results/runs/oracle16k-bf16-host_20261124_210455`.
   *Expected:* the count of turns whose correct history doesn't fit 16k drops from 23 toward 0. If it doesn't, stop and report.
7. Host free run of **TEST** with Q8_0 + S2a settings + `--compact-outputs` → session success, per-turn accuracy,
   validity, overflows. Also note how each custom (early-detail) task did.
8. Optional, only if time permits: a measured negative control. Plain truncation of each tool output to the first
   N characters (same budget) on the host, to show that truncation throws away data and compaction doesn't.

**Done when:** the oracle sizes table and the host TEST result exist. Commit. The Pi run for S5 happens in Phase 6.

---

## Phase 4: Make the quantized models (Task 5): laptop only  ⏱ 1–1.5 h (can overlap Phase 3)

1. Add the flag `--dump-prompts PATH` to `harness/run.py`: at the end of each session, append that session's
   final prompt text to PATH.
2. Run **DEV** on the host with Q8_0 + S2a settings + `--compact-outputs --dump-prompts results/calib/dev_prompts.txt`.
   Split it by task: the first 11 dev tasks (sorted) → `calib_own.txt`, the other 11 → `kl_eval.txt`.
   (Calibration and evaluation must not overlap.)
3. Generic calibration text: a wikitext-2 sample truncated to **the same number of tokens** as `calib_own.txt`
   → `calib_gen.txt`. Record the token counts.
4. Importance matrices from F16:
   ```
   llama-imatrix -m models/Qwen3-1.7B-F16.gguf -f calib_own.txt -o models/imat-own.dat -c 2048
   llama-imatrix -m models/Qwen3-1.7B-F16.gguf -f calib_gen.txt -o models/imat-gen.dat -c 2048
   ```
5. Five models (check first with `llama-quantize --help` that `--tensor-type` exists at this commit; if it
   doesn't, report back and make the mixed model with whatever per-tensor override the help lists):
   | File | Command (append `models/Qwen3-1.7B-F16.gguf models/<file> <type>`) |
   |---|---|
   | `Qwen3-1.7B-Q4_K_M.gguf` | `llama-quantize` … `Q4_K_M` |
   | `Qwen3-1.7B-Q4_K_M-igen.gguf` | `llama-quantize --imatrix models/imat-gen.dat` … `Q4_K_M` |
   | `Qwen3-1.7B-Q4_K_M-iown.gguf` | `llama-quantize --imatrix models/imat-own.dat` … `Q4_K_M` |
   | `Qwen3-1.7B-Q4_K_M-iown-mix.gguf` | `llama-quantize --imatrix models/imat-own.dat --token-embedding-type q8_0 --tensor-type attn_q=q8_0 --tensor-type attn_k=q8_0 --tensor-type attn_v=q8_0 --tensor-type attn_output=q8_0` … `Q4_K_M` |
   | `Qwen3-1.7B-Q4_0.gguf` | `llama-quantize` … `Q4_0` (on the A76 it may get repacked to the dotprod kernels → potentially faster decode) |
   Save every exact command into `results/quant_commands.md`.
6. KL-divergence vs F16 on `kl_eval.txt`:
   ```
   llama-perplexity -m models/Qwen3-1.7B-F16.gguf -f kl_eval.txt -c 2048 --kl-divergence-base models/f16.kld
   llama-perplexity -m models/<model>.gguf --kl-divergence-base models/f16.kld --kl-divergence      # each model, plus Q8_0
   ```
   Record mean KLD, 99th-percentile KLD and "same top token %" in `results/kld.md`.
7. Copy the five models to the Pi (`scp models/Qwen3-1.7B-Q4_* pi:~/ai624-grp1-a1/models/`). Check sizes and sha256 match.

**Done when:** `results/quant_commands.md` and `results/kld.md` exist and the models are on the Pi. Commit (docs only).

---

## Phase 5: Pi microbenchmarks of the quantized models  ⏱ ~1 h of Pi time (unattended)

On the Pi in tmux, one after another:
```
for m in Q4_K_M Q4_K_M-igen Q4_K_M-iown Q4_K_M-iown-mix Q4_0; do
  pi/run_llama_bench.sh -m models/Qwen3-1.7B-$m.gguf --tag q-$m --depths 0,4096,8192 -r 2
done
```
Also grep the bench/server logs for which buffer type/repack is used (`CPU_REPACK`, `q4_0_4x4`, etc.) and record it per model.

**Done when:** one row per model with size, pp/tg tok/s at each depth, J/token and the repack type.

---

## Phase 6: Pi lineage runs for S5 and S6 (Night 1)  ⏱ ~3 h Pi, unattended. Laptop work in parallel

Queue in one tmux script on the Pi (`pi/night1.sh`, commit it). Use Q8_0, S2a settings, the S4 thread setting:
1. **S5:** `python3 -m harness.run --split <PI9> --tag s5-compact --power --server-bin llama.cpp/build/bin/llama-server --model models/Qwen3-1.7B-Q8_0.gguf <fixed settings> --compact-outputs`
2. **S6 (answer-step cap):** the same + `--n-predict 160`, tag `s6-cap160`.
   - Motivation (verify from the steps.jsonl files): call steps never exceeded 69 generated tokens (median 23),
     while several answer steps hit the 512 cap re-listing whole watchlists. A cap of 160 should save ~20% of Pi wall time.

At the same time on the laptop (Night 1): host free runs of **TEST** with `--compact-outputs --n-predict 160` for
Q8_0 and each of the five Phase-4 models (~45 min each). Plus the host S6 result alone, for the S6 keep decision.

**S6 keep rule:** keep it if host per-turn accuracy and session success don't drop. If any answer step that was
correct at 512 fails at 160, discard S6 and record which step and why.

---

## Phase 7: Choose the quantization config: S7 (Task 5)  ⏱ 1 h + ~30 min Pi

1. One table per model: mean KLD, top-token %, host per-turn accuracy, host session success, validity,
   Pi tg tok/s @0/@8192, size, J/token.
2. **Keep rule:** keep the smallest model whose host per-turn accuracy is within 1 turn of Q8_0's (same S5/S6
   settings). Among models of the same size, prefer the lowest KLD. If no Q4 model passes, keep Q8_0 and
   record all Q4s as discarded, with the reason.
3. Separately, report the imatrix comparison (own traces vs generic) as its own finding, by KLD and per-turn accuracy,
   whichever model wins. This is a spec requirement.
4. Pi run of the kept model on `PI9` with `--power`, tag `s7-<model>`.

---

## Phase 8: KV-cache quantization: S8 (Task 5)  ⏱ ~1.5 h Pi

1. From Night 0's `kv-*` benches, tabulate tg/pp tok/s vs depth for FA off/on and f16 / q8q8 / q8q4, plus the 32k q8q8
   result (or the error, if it OOM'd). Explain using the S3 finding (long-context decode is compute-bound, not bandwidth-bound).
2. Pi runs on `PI9` on top of S7:
   - `s8-q8q8`: `--server-args "--cache-ram 0 -fa on -ctk q8_0 -ctv q8_0"`
   - `s8-q8q4`: `--server-args "--cache-ram 0 -fa on -ctk q8_0 -ctv q4_0"` (KIVI-*inspired*: keys need more precision than values)
   - Run one of them with `--no-mmap` added, to get an honest peak RSS (fixes the S3 RSS double-counting issue).
3. **Early-detail tasks decide:** if a KV type fails an early-detail custom task that passes with F16 KV, discard it
   and say so explicitly.
4. Context size: from the Phase 3 oracle sizes, if all tasks now fit 16k, keep 16k and report 32k only as a measured
   operating point (memory + speed). If some custom tasks still need more than 16k, rerun them at `--ctx 32768` with the kept KV type.

---

## Phase 9 (optional, only if Phases 1–8 are done): cold start for the demo  ⏱ 1 h

Add `--slot-file NAME` to the harness/server launch: start llama-server with `--slot-save-path <dir>`; after the
first prefill of the system prompt, `POST /slots/0?action=save` with that filename; on later starts,
`POST /slots/0?action=restore` before the first task. Measure cold time to first call with and without it (3 runs each).

---

## Phase 10: Final stack on the Pi (Night 2)  ⏱ ~3 h Pi, unattended

1. Full **TEST** split on the Pi with the final kept config, `--power`, fresh server start (cold-start number).
2. If a teammate has delivered a LoRA/AWQ GGUF (Task 6), run it on `PI9` afterwards as `s9-*`. Do not build it yourself.
3. Regenerate everything with `analysis/lineage.py`. Make the Pareto plots (energy per session vs session success,
   wall time vs per-turn accuracy) into `results/plots/`.

---

## Final deliverable check (report this to the user at the end)

- [ ] Each step S2a, S4–S8 (and S9 if any) has (a) motivation, (b) exact command, (c) delta on **every** metric,
      (d) explanation, and kept/discarded + reason.
- [ ] Full TEST split on the Pi exists for S2a (coverage) and for the final config.
- [ ] imatrix own vs generic comparison is reported.
- [ ] KV quantization was checked on the early-detail tasks.
- [ ] No throttled run in any table. Env/commit/build flags recorded with every result.
- [ ] Nothing was tuned on test tasks.
- [ ] Open issues / anything you skipped, listed honestly.

---

## Appendix A: `harness/compact.py`

```python
"""Generic tool-output compaction (spec Task 7: tool-output filtering).
Rule (same for every tool and task): any list of >MAX_NUM numbers is replaced by a summary
{n, first, last, min, max, mean}. Everything else is passed through unchanged."""
import ast, json

MAX_NUM = 8

def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def _walk(v):
    if isinstance(v, list):
        if len(v) > MAX_NUM and all(_is_num(x) for x in v):
            return {"_summary": f"{len(v)} numbers omitted", "n": len(v), "first": v[:3], "last": v[-3:],
                    "min": min(v), "max": max(v), "mean": round(sum(v) / len(v), 2)}
        return [_walk(x) for x in v]
    if isinstance(v, dict):
        return {k: _walk(x) for k, x in v.items()}
    return v

def compact(content: str) -> str:
    try:
        obj = json.loads(content)
    except (ValueError, TypeError):
        try:
            obj = ast.literal_eval(content)
        except (ValueError, SyntaxError):
            return content
    new = _walk(obj)
    if new == obj:
        return content            # untouched outputs stay byte-identical
    return json.dumps(new)
```
Checked against the host run `q8-cache-append-host_p2`: `get_stock_info` goes from 31.7k characters to about 350; total
tool-output characters drop from 340k to 153k. String lists (watchlists, stock lists) are deliberately left unchanged.

## Appendix B: `pi/night0.sh`

```bash
#!/usr/bin/env bash
# Run from the repo root inside tmux. Expected ~5.5-6 h. Most important first.
set -u
cd ~/ai624-grp1-a1
M=models/Qwen3-1.7B-Q8_0.gguf
SRV=llama.cpp/build/bin/llama-server

python3 pi/check_setup.py --fix-governor --models-dir models --llama-dir llama.cpp || echo "WARN: check_setup reported a FAIL"

# 1) Full frozen test split on the current best config (S2a on S3).  ~3-3.5 h
python3 -m harness.run --split test --tag s2a-q8-fulltest --power \
  --server-bin $SRV --model $M --ctx 16384 \
  --cache-prompt --append-prompt --server-args "--cache-ram 0"

# 2) Threads and core pinning.  ~45 min
for t in 1 2 3 4; do
  pi/run_llama_bench.sh -m $M --tag thr-t$t -t $t --depths 0,4096 -r 2
done
taskset -c 1-3 pi/run_llama_bench.sh -m $M --tag thr-t3-pin123 -t 3 --depths 0,4096 -r 2

# 3) Flash attention and KV-cache types vs depth.  ~1.5 h
pi/run_llama_bench.sh -m $M --tag kv-fa0-f16   --depths 0,8192,16384 -r 1 -- -fa 0
pi/run_llama_bench.sh -m $M --tag kv-fa1-f16   --depths 0,8192,16384 -r 1 -- -fa 1
pi/run_llama_bench.sh -m $M --tag kv-fa1-q8q8  --depths 0,8192,16384 -r 1 --ctk q8_0 --ctv q8_0 -- -fa 1
pi/run_llama_bench.sh -m $M --tag kv-fa1-q8q4  --depths 0,8192,16384 -r 1 --ctk q8_0 --ctv q4_0 -- -fa 1
pi/run_llama_bench.sh -m $M --tag kv-fa1-q8q8-32k --depths 28672 -r 1 --ctk q8_0 --ctv q8_0 -- -fa 1

echo "NIGHT0 DONE $(date)"
```
