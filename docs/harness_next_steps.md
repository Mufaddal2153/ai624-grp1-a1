# Harness category: next steps (H4–H9), for whoever picks this up

Status on 2026-12-17, branch `final-lineage`, commit dca0e17 or later.

## Where things stand

- **Current best stack: S11 + H3 + H1.**
  - Model: Q8_0 Qwen3-1.7B.
  - Speculative decoding: n-gram.
  - Client flags: `--compact-outputs --compact-lists 32 --answer-cap 48 --cap-strings 160 --dedup-text`.
- **Result on the Pi, full test split:** 45/71 turns, 5/15 sessions, 113/113 valid calls, 0 overflows, 1,823 s, 12.0 kJ.
- **Where to read more:**
  - Candidate table and results: [`results/harness_improvements.md`](../results/harness_improvements.md).
  - Lineage: [`results/lineage.md`](../results/lineage.md).
  - Keep rules (pre-registered): [`results/overnight_preregistration.md`](../results/overnight_preregistration.md).
- **Already measured:**
  - H1+H2 discarded.
  - H3 kept.
  - H1 on top of H3 kept, but the gain is within noise.
- **Not tried yet:** H4–H9, described below.
- **Where the time goes now:** decode is 59% of Pi wall time and prefill only 38%. Shrinking prompts further pays less now. The accuracy ideas (H4, H5, H8) and the time-to-first-call idea (H6) are the most useful.

## How to run a candidate (the protocol every H step followed)

1. **Write the keep rule first.** Append it to `results/overnight_preregistration.md` before running anything. It holds the thresholds and the order of evaluation. Use the current stack as the parent.
2. **Dev split on the laptop.** The parent reference is 44/122 turns, 2/26 sessions and 1,739 s, from S11+H3+H1:
   ```
   bash harness/run_h_host.sh <tag> dev 8091 --cap-strings 160 --dedup-text <new flag>
   ```
   - Laptop: Arc GPU, Vulkan build.
   - The script already passes the S11 flags plus `--cold-task-start`.
3. **Test split on the laptop**, only if dev passes. The parent scores 45/71 turns, 5/15 sessions, 100% valid, and the score must be at least that. Compare task by task with the parent run under `results/runs/`.
4. **Pi run.** First use the 7-task set: 101, 111, 113, 120, 130, custom_long_context_01 and custom_long_context_03. The parent took 919 s. Start it inside tmux on the Pi:
   ```
   tmux new -d -s h 'bash pi/run_one.sh <out-name> models/Qwen3-1.7B-Q8_0.gguf \
     "--cache-ram 0 -fa off -ctk q8_0 --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8" \
     multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_113,multi_turn_long_context_120,multi_turn_long_context_130,custom_long_context_01,custom_long_context_03 \
     --compact-outputs --compact-lists 32 --answer-cap 48 --cap-strings 160 --dedup-text <new flag> \
     2>&1 | tee -a results/night3.log'
   ```
   - Only run the full test split for the final stack.
   - `run_one.sh` aborts if another llama-server is running or the CPU governor isn't `performance`.
   - It waits until the Pi has cooled to 50 °C or less before starting.
5. **Add the result to the reports.** Put the step in `analysis/lineage.py`, in `HARNESS_DEV`, `HARNESS_TEST` or `HARNESS_PI`. Add its prose to `analysis/lineage_template.md`. Then regenerate the lineage:
   ```
   PYTHONIOENCODING=utf-8 py -3 analysis/lineage.py
   ```
   Update the status column in `results/harness_improvements.md`. Discarded steps stay in the tables.
6. **Rules for every candidate:**
   - A rule must be generic. Never key it on a tool name or a task id.
   - Prompts may only grow at the end (append-only), so the cached prefix stays byte-identical. If a step breaks this, it must measure the cost.
   - Run `py -3 -m harness.selftest --compact --harness` before any Pi run.

Code map:
- The session loop is `run_session` in `harness/run.py`.
- Tool outputs are shown to the model around `run.py:200–215`: first through `compact()`, then through `OutputFilter.apply()` in `harness/outfilter.py`.
- Model requests go through `complete_step`.
- The prompt is rendered by `srv.render(messages, tools, …)` and extended with `splice_prompt`.

---

## H6: System-prompt KV snapshot (speed: time to first call) — suggested first

- **Problem:** the first call takes 82.8 s warm and 89.8 s cold on the Pi. Most of that is the prefill of the system prompt, which holds the 30 tool schemas (about 3k tokens).
- **Change:**
  - Start llama-server with `--slot-save-path <dir>`.
  - Once, after the system prompt has been processed, save the slot's cache to disk: `POST /slots/0?action=save` with `{"filename": "sys.bin"}`.
  - At the start of a session, restore it with `POST /slots/0?action=restore`. The first request then only processes the user turn.
- **Where:** add a `--slot-snapshot FILE` flag in `run.py`.
  - First run: render the system prompt alone, send it with `n_predict: 0`, then save.
  - Later sessions: restore before the first `complete_step`.
  - Server start-up flags live in `harness/server.py`.
- **Things to check:**
  - The restored tokens must be exactly the prefix of the first prompt. Log `prompt_cached` on step 1; it should be about 3k.
  - `--cold-task-start` currently sends `cache_prompt=false` on a task's first request, and that would ignore the restored cache. Send it with `cache_prompt=true` after a restore. This still doesn't depend on task order, because the snapshot is always the same.
  - Measure the cold path as well: process start, model load, restore, first call. This is the spec's "cold time to first call", and the demo shows it.
- **Expected:** time to first call falls from about 85 s to a few seconds. Accuracy should be identical, because the cache contents are the same.

## H4: Act-on-promise continuation (accuracy)

- **Problem:** sometimes the model writes an answer that announces an action ("I need to retrieve…", "let me check…") but contains no call, so the turn ends with nothing done. Task 146 shows this, with an empty turn.
- **Change:** when the reply has no tool call and the text promises an action, request one continuation. That request is the prompt plus the reply plus `<tool_call>\n`, so the model must emit a call.
- **Limits:**
  - At most one continuation per step.
  - The rule must be generic: a small list of first-person future-action phrases, never tool names.
- **Where:** in `run_session` after `parse_reply(...)`, when `kind` is not `"calls"`. Reuse `complete_step` with `cache_prompt=True`; the prefix is unchanged, so the cache still holds. Log a `"continued": true` field on the step.
- **Risk:** a forced call where no call was needed, which is a wrong action. Before running anything, count on dev how many answers would trigger the rule and read them.
- **Keep rule idea:** dev turns above 44 and no task loses a turn; then test turns of at least 45.

## H5: Facts ledger (accuracy on early-detail tasks)

- **Problem:** the custom early-detail tasks (01, 02, 04) need an id, balance or symbol from early in a session that is 16k–32k tokens long. The model loses it (lost in the middle).
- **Change:** at the start of each new user turn, add one short system line listing what has been seen so far. Example: `Known so far: order ids 12446, 12497; balance 10000.0; symbols NVDA, AAPL`.
- **How the values are found:** taken from earlier tool outputs by generic rules (keys ending in `id`, `balance`, `symbol` or `price`). No task-specific code.
- **Where:** in `run_session`, at `messages += user_msgs`. Add the line to the user message. Don't edit earlier messages, so the prompt stays append-only and the cache valid.
- **Risk:**
  - About 20–60 extra tokens per turn.
  - The model may act on a value in the ledger that the user did not ask about.
- **What to check:** custom 01–04 sessions above all; dev and test turns must not fall.

## H8: Actionable tool errors (accuracy)

- **Problem:** after a tool returns an error (wrong enum value, missing argument), the model often repeats the same bad call or switches to an unrelated action.
- **Change:** when a tool's output contains an `error` key, add one line built from that tool's schema, such as the allowed values or the required arguments. It must never contain the answer.
- **Where:** in the tool-output loop in `run_session`, next to `ofilt.apply`. The schemas come from `bfcl.load_schemas`.
- **What to check:** count how often errors occur on dev first. If they are rare, the step will be within noise; say so and drop it.

## H7: Schema compaction (speed)

- **Problem:** the system prompt holds about 3,062 tokens of tool descriptions. That cost is paid in every first-task prefill, and every decode step attends over those tokens.
- **Change:** shorten each tool's and each parameter's description, for example to the first sentence. Keep every argument, its type and its enum values.
- **Where:** `to_openai_tools` in `harness/bfcl.py`, behind a flag.
- **Risk:** call validity or tool choice gets worse, so report validity separately.
- **Interaction:** if H6 is kept, the first-prefill gain is mostly gone already. The only remaining benefit is a slightly cheaper decode step, so run H6 first and decide afterwards.

## H9: Context-budget sweep (trade-off study, optional in the spec)

- **Problem:** long sessions still decode at depth, and decode is now 59% of wall time.
- **Change:** once the prompt passes a budget B (for example 6k, 8k, 12k), replace the oldest tool outputs with a one-line stub. Each such cut breaks the prompt cache once, so measure that cost.
- **What to report:**
  - A curve for each B: success, wall time and energy.
  - The early-detail custom tasks, which are the ones expected to suffer.
- **Where:** in `run_session` before `srv.render`. Edit `messages`, then set `prev_prompt = None` so the next prompt is fully re-rendered. That means one cache miss, and it is visible as `prompt_mode` in the step log.
