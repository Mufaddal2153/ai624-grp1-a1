# Client harness

Runs BFCL tasks through `llama-server` and logs the spec's metrics. Python standard library only, so it runs
unchanged on the laptop and the Pi.

```
harness/
  run.py       CLI: task loop, logging, resume, power, cold/warm start
  server.py    llama-server client; can launch the server so cold start and peak memory are measured
  validity.py  parses <tool_call> blocks; call validity = well-formed + existing tool + schema-valid arguments
  bfcl.py      loads our frozen split and 30 tool schemas; executes calls on BFCL's own classes; scores with
               BFCL's own checker
```

## Run

Baseline on the Pi (stateless, prompt cache off, the harness launches the server):

```bash
python3 -m harness.run --split test --tag baseline-bf16 --power \
    --server-bin llama.cpp/build/bin/llama-server --model models/Qwen3-1.7B-BF16.gguf \
    --ctx 16384 --server-args "--cache-ram 0"
```

Development on the laptop: same command with `--server-bin external/llama-win/llama-server.exe`, a dev task id
or `--split dev`, and without `--power`. Never develop against `--split test`.

Resume after a power cut: rerun with `--out results/runs/<the run's folder>`; finished tasks are skipped.

`--split` accepts `test` / `dev` (11 / 22 BFCL tasks from `tasks/bfcl_split.json`, then the 4 / 4 custom tasks
from `tasks/custom_tasks.jsonl`), `bfcl-test`, `custom-test` (and `-dev`), or comma-separated task ids.

Self-test after any change: `python -m harness.selftest` replays every task's answer key through the real loop
with a fake server. A perfect agent must score 1.0 on everything (currently all 41 tasks pass).

Custom tasks: session success = their functional check (`tasks/custom_checks.py`) on the final backend state, so
any correct route passes; BFCL's checker result is kept as `bfcl_checker_success`. Rebuild and re-verify them with
`python tasks/build_custom_tasks.py --url <running llama-server>`.

## One step

1. Render the prompt with `/apply-template` (tool schemas + full history, `enable_thinking: false`).
2. Send it to `/completion` with `cache_prompt` false (baseline) or true (Task 4).
3. Parse `<tool_call>` blocks and check validity.
4. Execute valid calls on BFCL's backend classes (long-context mode); invalid calls get an error message back.
5. Append the reply and tool outputs to the history. A reply with no call ends the user turn.

## Output (`results/runs/<tag>_<timestamp>/`)

- `steps.jsonl`, one line per model request: prompt tokens, tokens processed vs cached, generated tokens,
  prefill / decode / tool / render ms, latency, calls with validity errors, tool outputs, raw output,
  `prefix_identical` (does the prompt extend the previous prompt + output unchanged?).
- `sessions.jsonl`, one line per task: session success (BFCL official checker), per-turn correctness and accuracy,
  call validity, token and time totals, warm and cold time to first call, peak server RSS, temperature,
  `get_throttled`, energy (with `--power`).
- `run_<attempt>.json`: settings, server command, `/props`, git commits. `env_<attempt>.json`: `check_setup.py`
  report (Pi only). `server_<attempt>.log`, `power.jsonl`.

## Design decisions

| Decision | Why |
|---|---|
| Render with the server's own template endpoint, then call `/completion` | The harness sees the exact prompt text and raw output on every step: needed to count tokens, judge validity ourselves, and check that history re-renders identically (Task 4). |
| Execute and score with BFCL's own code | Scoring matches the official benchmark; nobody can say we changed the tools or the checker. |
| Session success = BFCL `multi_turn_checker`; per-turn accuracy = the same state + response checks on every turn, without stopping at the first failed turn | The spec asks for both, and they can diverge. |
| Thinking off (`enable_thinking: false`) | At about 1.4 tokens/s on the Pi, thinking tokens would multiply every turn's latency, and Qwen3's template strips old thinking, which breaks prompt caching. |
| Greedy decoding (temperature 0), fixed seed | Repeatable runs, so differences between lineage steps come from the change, not from sampling. No grammar constraints, as the baseline requires. |
| Invalid call → error message returned to the model, turn continues | Same handling for every configuration; the model gets a chance to correct itself, as with a real tool. |
| At most 20 model requests per user turn | Same limit as BFCL's own runner. |
| Same 30 tools offered on every task | The spec's agent has one fixed tool set. |
| Prompt overflow → session recorded as failed (`context_overflow`) | llama-server refuses prompts larger than the context; the baseline's 16k limit on 32k tasks is a measured failure, not hidden. |

## Known finding (from the first dev run)

Qwen3's template adds an empty `<think></think>` block when generating, but drops it when re-rendering earlier
assistant turns. `prefix_identical` is therefore false on every step, and prompt caching would re-process from that
point. Irrelevant for the stateless baseline; must be fixed in Task 4.
