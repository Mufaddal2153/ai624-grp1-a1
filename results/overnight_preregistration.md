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
