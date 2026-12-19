# Overnight steps after S5b: pre-registered keep rules (written 2026-12-17 04:05, before any of these runs)

Last accepted config: **S5b** = Qwen3-1.7B Q8_0, 16k context, prompt cache + append-only prompts, `--cache-ram 0`,
3 threads (S4), flash attention off (S4b), `--compact-outputs --compact-lists 32`.
Pi task set (as Night 1 S5a/S5b): BFCL 101, 111, 113, 120, 130 + custom 01 (early detail), 03.
Host accuracy: frozen test split (15 tasks) on the Arc GPU, cold task start (as the S5b host run).

## S8: quantized K cache (`-ctk q8_0`, V stays F16; flash attention stays off)
- Why K only: a quantized V cache requires flash attention in llama.cpp (`llama-context.cpp:4131`), and S4b
  turned flash attention off (it was 2.4–2.8× slower at decode). Night 0 measured q8_0 K+V *with* flash attention.
- Parent: S5b. Pi run only (KV type is a runtime setting; the Pi run is checked against the S5b host run).
- **Keep if:** turns correct on the 7 Pi tasks not fewer than S5b (22/31), custom 01 keeps its 5 correct turns,
  and wall time not more than 5% above S5b (2,451 s). Peak RSS is reported either way.
  Otherwise **discarded** (reported with its memory saving).

## S9: LoRA distillation from Qwen3-8B (teacher) traces
- Motivation (dev split, same S5b settings, Arc GPU): teacher 8B vs student 1.7B, measured before training.
- Data: teacher outputs from **dev** tasks only, only in turns the checker marks correct; test never seen.
- Fixed hyper-parameters (no tuning on test): rank 16, alpha 32, dropout 0.05, all attention + MLP projections,
  lr 1e-4 cosine, 3 warm-up steps, 2 epochs, 4 sessions per optimizer step, seed 624. Sessions longer than the
  memory limit found in the smoke test are dropped and reported.
- Deployed as: adapter merged into BF16 weights → `convert_hf_to_gguf.py --outtype f16` → `llama-quantize Q8_0`
  (same format as the parent, so the comparison is weights only).
- Dev results are reported but are **in-sample** (trained on dev traces). **Test decides.**
- **Keep if (host test split, 15 tasks):** turns correct > S5b's 45/71, sessions not fewer than S5b's 5/15,
  call validity ≥ 99%. Then run on the Pi (7 tasks) for latency/energy and the Pi/host spot check.
  Otherwise **discarded**, with the per-task changes reported.

## S9b: one LoRA retry, 1 epoch (written 2026-12-17 07:20, after S9 was discarded, before training)
- Why this variant: S9 failed by repeating identical read-only calls (78 repeats on test vs 6 for S5b; the teacher
  makes none), with training loss 0.21 after 2 epochs on 200 targets. Hypothesis: over-training on 24 sessions.
  The one variable changed is training length: **1 epoch** (6 optimizer steps), everything else as S9.
- Only this one retry is run, so the test split is not used to search over settings. It is still a second look at
  test for the same idea; that is reported with the result.
- Checks: repeated identical calls on test (S9: 78, S5b: 6) are reported as the measurement of the hypothesis.
- **Keep rule: the same as S9** (host test turns > 45/71, sessions ≥ 5/15, validity ≥ 99%), then the Pi.

## S7: 4-bit weights (Q4_K_M), plain vs imatrix (own traces) vs imatrix (generic text)
- Parent: the last accepted step at the time (S9 if kept, else S8/S5b). Three GGUFs from the same F16 file.
- imatrix "own traces": the dev-split teacher/student prompt chains (no test tasks). "Generic": wikitext-2 train
  (already in the local Hugging Face cache), same token budget.
- **Choose among the three** by host test turns correct (ties: sessions, then validity). **Keep the chosen Q4 if**
  its turns correct are not more than 2 below the parent's on host test and sessions not fewer by more than 1, and
  the Pi run (7 tasks) is faster in wall time. Otherwise discarded (quality loss or no speed gain reported).

## Final stack
- The kept chain run on the Pi on **all 15 test tasks** (latency, energy, memory, thermals) and on the host.

## S10: answer-length cap (written 2026-12-17 09:45, before any run)
- Motivation (S8, Pi, full test split): final-answer steps are 2,581 s of decode = 49% of the 5,288 s wall time
  and 81% of generated tokens (10,969 of 13,589). BFCL scores calls and the custom checks read backend state, so
  the prose is never scored; it only matters as history for later turns. All 88 call outputs start with
  `<tool_call>` (none has leading prose), so an answer is recognisable from its first token.
- Change: harness `--answer-cap 48`. Each step is requested with n_predict = 48. If the output is a tool call cut
  at the limit, it is continued (prompt + output, up to the normal 512 in total); if it is prose, it ends there.
  48 chosen from the S8 run only (5 of 88 calls are longer than 48 tokens; estimated saving ~1,900 s if routes do
  not change). No test-set tuning: one value is run.
- **Keep if:** host test turns ≥ 45/71, sessions ≥ 5/15, validity ≥ 99%, custom 01 keeps 5/6 turns; then the Pi
  7-task run must be faster in wall time than S8 (2,500 s). Otherwise discarded.

## S11: prompt-lookup speculative decoding (written 2026-12-17 09:40, before any run; parent S10 if kept)
- Motivation: after S10 the decoded tokens are mostly tool calls, whose JSON scaffold, tool names and arguments
  (symbols, order ids, user ids) are copied from earlier context; decode runs at 3–5 tok/s on the Pi while a
  small batch prefills at ~25 tok/s (S4b, flash attention off), so verifying a few drafted tokens in one batch can
  be cheaper than decoding them one by one.
- Change: llama-server `--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8`
  (lookup 3 tokens, draft up to 8; the usual prompt-lookup setting, not tuned). Greedy decoding, so outputs
  should be identical apart from batch-size numerics.
- Host run (Arc GPU) checks outputs only; the speed is measured on the Pi.
- **Keep if:** host test turns and sessions not lower than the parent's, and the Pi 7-task wall time is lower
  than the parent's. Reported: draft acceptance, decode tok/s at matched depth.

## Harness category (written 2026-12-17, before any run; parent: S11 final stack)
Candidates and measured motivation: `results/harness_improvements.md`. Server, weights and server flags fixed at
S11; only client flags change. Order: dev split on the laptop (Arc GPU, cold task start), then the frozen test
split on the laptop, then the Pi (7-task set first, full test split for the final harness stack).

### H1 + H2: repeated-text dedup and repeated-call stub (one step, both flags)
- Change: `--dedup-calls` (H2) and `--dedup-text` (H1), applied after S5a/S5b compaction. Thresholds fixed now,
  not tuned: strings longer than 200 characters; ticker mask = words of 2–5 upper-case letters.
- Prediction: on test, task 120 stops looping or at least stops overflowing; tokens processed fall; other tasks
  mostly unchanged (7 of 20 order-detail outputs are repeats).
- **Keep if:** dev turns not lower than an S11 reference dev run (same server and client flags, no H flags) by more than 1;
  then host test turns ≥ 45/71, sessions ≥ 5/15, validity ≥ 99%; then the Pi 7-task wall time lower than S11's
  (1,710 s). Otherwise discarded.

### H3: long-prose cap (parent H1+H2 if kept, else S11)
- Change: `--cap-strings 160` (cut at the last space before 160 characters, marker with characters omitted).
  One value, chosen before any run from the shape of the outputs (first sentence of each paragraph survives).
- **Keep if:** the same conditions as H1+H2 against its parent.

### H1 + H2 dev result (recorded 2026-12-17 14:40) -> discarded on dev, test not run
- S11 reference dev 43/122 turns, 2/26 sessions, 4 overflows, 2,014 s; H1+H2 dev 41/122, 2/26, 0 overflows,
  1,718 s. -2 turns > tolerance 1: discarded under the rule above. All of the loss is task 126: the H2 stub broke a
  read-only loop that BFCL had scored correct (no state change), the model then called `fund_account` /
  `withdraw_funds` (state changes, turn wrong), and later looped by alternating two read calls, which the stub
  does not stop. The H1+H2+H3 dev run was stopped (its parent was discarded).

### H1 alone and H3 alone (written 2026-12-17 14:40, before either run; parent S11)
- H1 alone (`--dedup-text`): added because the dev loss came from the H2 stub, not from the text dedup (H1 only
  replaces repeated paragraphs inside outputs, it never replaces a whole result). Same thresholds as above.
- H3 alone (`--cap-strings 160`), as pre-registered for the case that H1+H2 is not kept.
- Same keep rule for each: dev turns ≥ 42/122 (S11 reference 43 − 1); then host test turns ≥ 45/71, sessions ≥
  5/15, validity ≥ 99%; then the Pi 7-task run faster than S11 (1,710 s). If both pass dev, H3 is tested first
  (larger expected saving) and H1 is then tested on top of it.

### H3 result (recorded 2026-12-17 16:00) -> kept
- Dev 44/122 (≥ 42), host test 45/71, 5/15, 160/160 valid (same turns on every task as S11), Pi 7-task 928 s vs
  1,710 s. All conditions met.
- H1 alone dev 44/122 (passed); H1 on top of H3 dev 44/122 (passed): now on host test and the Pi 7-task set.

### H1 on top of H3 result (recorded 2026-12-17 16:50) -> kept (marginal)
- Dev 44/122, host test 45/71, 5/15, 160/160, Pi 7-task 919 s (< 1,710 s; vs its parent H3 928 s, −1%, within
  noise). Final harness stack (S11 + H3 + H1) on the Pi, full test split: 45/71, 5/15, 0 overflows, 1,823 s.

### H6 system-prompt KV snapshot (written 2026-12-19 21:15, while the host test run was in progress; parent S11 + H3 + H1)
- Note on order: the host test run (`h6-test-host`) started at 21:05, before this entry was written. The rule below
  is the one H6 was designed for (speed only) and was not changed after seeing any score.
- Change: `--slot-snapshot` (harness/run.py `SlotSnapshot`). Dev run skipped: H6 changes no prompt text, only where
  the first 3,006 tokens of each task's KV cache come from.
- **Keep if:** host test 45/71 turns, 5/15 sessions, validity ≥ 99%, with the same per-turn result on every task as
  the parent `h13-test-host_20261217_155407`; every task's first request processes < 200 prompt tokens; and on
  the Pi the warm time to first call drops below 20 s (parent 82.8 s). Tokens may differ slightly from the parent
  (the prefix is prefilled in a different batch split), so generated-token counts are reported, not required equal.

### H6 host result (recorded 2026-12-19 21:45) -> host conditions met, Pi pending
- `h6-test-host_20261219_210451`: 45/71, 5/15, 160/160 valid; per-turn result identical to the parent on 15/15 tasks, and generated tokens
  identical on 15/15. First request of every task processed 18–61 prompt tokens (parent 3,024–3,067); 3,006 come
  from the snapshot (restore ~70 ms on the laptop). Host wall times are not comparable: demo rehearsals shared the
  GPU during this run. Remaining condition: Pi warm time to first call < 20 s (parent 82.8 s).

### H6 Pi result (recorded 2026-12-19 22:45) -> kept
- `h6-snapshot_n4` (7-task set, `pi/run_one.sh`, same flags as the parent `h13-cap160-dedup_n3` + `--slot-snapshot`):
  22/31 turns, 3/7 sessions, all calls valid, per-turn result identical to the parent on 7/7 tasks, 0x0, Tmax 70.0 °C (power log).
- Keep condition met: the warm time to first call of the first task fell from 83.8 s to 7.1 s (first request 3,062 → 56
  prompt tokens, 78.8 s → 1.9 s prefill; restore 0.10 s). Task 101 wall 135.6 → 58.7 s.
- Only the first task gains: `run_one.sh` keeps the server warm across tasks (no `--cold-task-start`), so in the parent
  tasks 2–7 already reused the previous task's cached system prompt. Their first requests are unchanged (±3 tokens).
- The 7-task wall went **up**, 919 → 1,258 s (energy 6.1 → 8.4 kJ), all from task 120: 35 → 60 steps (879 → 1,433
  generated tokens). Both runs score 0 on 120. With H6 the Pi now takes exactly the host's route on 120 (same call
  sequence and 1,433 vs 1,424 tokens as both host runs, including a `get_transaction_history` step), while the parent Pi
  run diverged at step 10 (`withdraw_funds`). Cause: without H6 a task's starting cache state depended on the task
  before it; H6 restores the same state at every task start, which is what `--cold-task-start` does on the host. So
  H6 removes a task-order dependence of the Pi runs; the wall change is a route change on a failing task, not a cost
  of H6. Excluding 120: 681 → 600 s (−12%, from task 101).
- Cold start, demo CLI (`demo-demo_01_20261219_223109`, snapshot file already on disk): process start → first call
  11.4 s (parent harness 90.3 s). Caveat: the model (1.9 GB) and snapshot (264 MB) were in the page cache (restore
  0.10 s ≈ 2.6 GB/s, faster than the USB drive). From storage, add about 12 s for the model (16.6 s load measured
  2026-12-16) and about 1.4 s for the snapshot at ~190 MB/s: about 25 s. Needs `drop_caches` (sudo) to measure.

### H6 paired check on 4 more tasks (recorded 2026-12-19 23:35; requested after the keep decision, not part of the rule)
- Tasks 135, 142, custom 02, custom 04 (test split, not in the 7-task set). Both runs on the Pi with `--cold-task-start`,
  so every task starts from the same state: `h6b-control_n4` prefills the system prompt per task, `h6b-snapshot_n4`
  restores it (existing file, not rebuilt; restore 0.10 s).
- Accuracy: per-turn result identical on 4/4 tasks (20/23 turns, 2/4 sessions both), 28/28 valid both, same step
  counts, generated tokens within ±6 per task; both also match the full-split Pi run `final-h13-full-test_n3` task for task.
- Per task, first request 3,024–3,041 → 18–35 prompt tokens (77 s → ~1 s prefill); warm first call 81.5–85.4 s →
  5.2–9.2 s.
- 4 tasks total: wall 827 → 529 s (−36%), prefill 484 → 178 s, decode 336 → 341 s (unchanged), energy 5.6 → 3.5 kJ
  (−38%), peak RSS 5.01 GiB both, 0x0, Tmax 70.0 °C (power log).
- Cold start (first task, process start → first call): 91.9 → 15.9 s (page-cached files, see caveat above).
- Reading: H6 saves one ~77 s system-prompt prefill per session that starts from a clean state (every demo, every
  `--cold-task-start` run, every cold start); it costs nothing in accuracy or decode. In a warm multi-task run it only
  helps the first task, as the 7-task run showed.

### H10 answer cap continues prose-then-call (written 2026-12-20, before any H10 run)
- **Motivation (measured):** S10 continues a capped output only if it *starts* with `<tool_call>`. When the model
  writes prose first, the call is cut at 48 tokens, is invalid (unclosed `<tool_call>`), and the model tends to
  repeat it until the step limit. Parent dev run `h13-dev-host_20261217_152450`: 38 such steps, all in task 131
  (13 step-limit hits in the run, 436 calls, 377 valid). Test split: 0. Demo rehearsal demo_03: 19 in one turn
  (demo tasks are not used for this decision).
- **Change:** `--cap-continue-anywhere`: continue a capped output if `<tool_call>` appears anywhere in it. Prose
  without a call is still cut at 48 tokens. Prompt construction is unchanged.
- **Parents:** host runs without H6 (`h13-dev-host_20261217_152450`, `h13-test-host_20261217_155407`; H6 is
  output-neutral on the host, 15/15 identical tokens), Pi run with H6 (`h6-snapshot_n4`, the current stack).
- **Expected:** the 38 unclosed-call steps on dev disappear; task 131 may change route. Test split and the Pi
  7-task set should be unchanged, since the trigger never occurs there.
- **Keep if, in order:** (1) dev: unclosed-call steps < 38, turns ≥ 43/122 (parent 44 − 1), sessions ≥ 2/26,
  validity not lower than 377/436; (2) host test: ≥ 45/71, ≥ 5/15, validity ≥ 99%; (3) Pi 7-task set: same turns
  on every task as `h6-snapshot_n4`, wall no more than 5% above 1,258 s. If (1) passes only because nothing else
  changed (same turns everywhere), it is still kept as a fix: it removes invalid calls at no cost.
- Run order note: to save time on 2026-12-20 the dev, test and Pi runs were started together, after this rule was
  written. The decision still applies the conditions in order: the Pi result counts only if dev and test pass.

### H10 result (recorded 2026-12-20 01:40) -> kept (a fix; no score change)
- Dev `h10-dev-host_20261220_005702`: unclosed-call steps 38 → 0 (condition < 38), turns 44/122 (≥ 43), sessions
  2/26 (≥ 2), validity 377/436 = 86.5% → 396/417 = 95.0%, steps 521 → 503, step-limit hits 13 → 12, overflows 1 → 1.
  Only task 131's output changed (69 → 51 steps, valid calls 26/65 → 45/46, same turns 2/7).
- Test `h10-test-host_20261220_005702`: 45/71, 5/15, 160/160; per-turn result and generated tokens identical on
  15/15 tasks (the trigger never occurs on the test split).
- Pi `h10-anywhere_n4` (7 tasks, with H6): identical per-turn results, steps and generated tokens on 7/7 tasks; wall
  1,258.4 → 1,260.3 s (+0.15%, within 5%), energy 8.44 → 8.42 kJ, 95/95 valid, 0x0.
- Reading: H10 removes a failure mode of S10 (a call after prose cut at the cap and retried until the step limit)
  at no measurable cost. It does not make a wrong action right (task 131 still fails the same turns).

### Final stack on the full test split (recorded 2026-12-20 02:30)
- `final-h10-full-test_n4` (S11 + H3 + H1 + H6 + H10, Pi): 45/71, 5/15, 144/144 valid, 0 overflows, the same per-turn
  result on 15/15 tasks as `final-h13-full-test_n3` and as the host twin. Wall 1,823 → 2,225 s and energy 12.0 →
  14.7 kJ, all from route changes on 120 (35 → 60 steps) and 123 (8 → 10). Without those two: 1,514 → 1,456 s.
  Cold start 13.8 s, warm first call 7.2 s. Correction to the H6 Pi note: H6 does not make every Pi route match the
  host (123 moved away from it, and 113 differs in every Pi run). The cause is numerical, not only task order.
