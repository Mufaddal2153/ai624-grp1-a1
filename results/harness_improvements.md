# Harness improvements (client-side category)

Changes to what our client sends to the model and how it reacts to the model's output. The model weights,
llama-server build and server flags stay as in the final model/runtime stack (S11). Each item is measured the same
way as the lineage: dev split on the laptop first, then the frozen test split on the laptop, then the Pi, with a
keep rule written before the run (`results/overnight_preregistration.md`, section "Harness category").

Baseline for this category: **S11** (final stack). Pi, full test split: 45/71 turns, 5/15 sessions, 3,025 s,
20.5 kJ; prefill 1,931 s = 64% of wall time.

## Measured motivation (S11, Pi, full test split, `results/runs/final-s11-full-test_n2`)
- `get_order_details` in long-context mode returns 8 filler prose paragraphs (`metadata.company_overview`,
  `technical_analysis`, `future_outlook`, `market_analysis`, `financial_highlights`, `historical_performance`,
  `risks`, `sustainability_initiatives`), 7,347 characters ≈ 1,594 tokens per call. It is the only tool with
  long prose. It was called 20 times; 7 of those returned exactly the same text as an earlier call in the task.
- 1,492 of 1,931 s of prefill is in the steps right after such outputs.
- Task 120 repeats `get_order_details` 7 times with identical arguments, reaches 15,114 tokens and overflows;
  its 811 s are 27% of the run (prefill 747 s). The 5 repeats that follow an identical call cost 577 s of prefill.
- No task question asks about that prose (searched all dev and test questions), and BFCL scores calls and backend
  state, never the prose.
- Failures left: wrong actions (113, 120, 121, 123, 141), a turn answered with a promise and no call (146,
  `empty_turn_model_response`), and last turns that need an early detail (custom 01: order id 12446 in a message;
  02: balance; 04: a cancel message).

## Candidate list

| Id | Change | Targets | Expected effect | Risk | Status |
|---|---|---|---|---|---|
| H1 | **Repeated-text dedup**: within a task, a long string (> 200 chars) the model has already seen (compared after masking ticker-like upper-case words) is replaced by a one-line reference | repeated prose (7 of 20 outputs) | less prefill on repeats; context shorter | low: text was already shown once | with H2: discarded on dev; on top of H3: **kept (marginal, −1%)** |
| H2 | **Repeated-call stub**: if a call has the same name and arguments as an earlier call in the task and returns exactly the same output, the model sees `same result as step N, nothing changed` instead of the output | loops (task 120) | prefill saved per repeat; the explicit "nothing changed" may break the loop and the overflow | breaking a loop can trigger state-changing actions | **discarded** on dev (with H1) |
| H3 | **Long-prose cap**: any string longer than N characters is cut at a word boundary with a marker of how much was omitted (same idea as the S5b list cap, for text) | first-time `get_order_details` outputs (13 of 20) | ~1,500 tokens less per call | a task needing that prose (none found) | **kept** (Pi wall −46%, accuracy equal) |
| H4 | **Act-on-promise continuation**: if an answer announces an action ("I need to retrieve…", "let me…") and has no call, request one continuation with `<tool_call>` already started | empty turn (146) | +turns where the model stalls | wrong forced calls; count on dev first | listed |
| H5 | **Facts ledger**: append one short line to each new user turn listing ids, balances and symbols seen so far (append-only, cache stays valid) | early-detail failures (custom 01, 02, 04) | +turns on lost-in-the-middle tasks | a few tokens per turn; may distract | listed |
| H6 | **System-prompt KV snapshot**: save the slot's KV for the system prompt once (`--slot-save-path`, `/slots?action=save`) and restore it at start | warm first call 83 s, cold 90 s | time to first call → seconds | none on accuracy | implemented (`--slot-snapshot`); host test: same 45/71, 5/15, same turns on 15/15 tasks; first request 18–61 instead of ~3,050 prompt tokens; Pi: first-task warm first call 83.8 → 7.1 s, cold start 90 → 11.4 s (page-cached), same turns; **kept** |
| H7 | **Schema compaction**: shorten tool descriptions in the system prompt (3,062 tokens) without dropping arguments | first-task prefill, attention cost per decode step | small speed gain | call validity / wrong tool; measure | listed |
| H8 | **Actionable tool errors**: when a tool returns an error, add the allowed values / the call that would fix it (from the schema) | wrong-action turns after errors | +turns | must stay generic, no answer leakage | listed |
| H9 | **Context-budget sweep**: drop the oldest tool outputs once the context passes a budget (one cache break each time) | overflow, decode cost at depth | operating point vs success/latency/energy (spec, optional) | early-detail loss; re-check custom tasks | listed |

| H10 | **Answer cap continues prose-then-call**: S10 continues a capped output only if it *starts* with `<tool_call>`; when prose comes first the call is cut at 48 tokens, stays unclosed and the model retries until the step limit | 38 unclosed-call steps on the dev split (h13-dev-host), 19 in one demo rehearsal (demo_03 turn 5), 0 on the test split | fewer wasted steps, turns not lost to the step limit | prose before calls is sometimes a wrong action anyway | **kept** (`--cap-continue-anywhere`): dev unclosed calls 38 → 0, validity 86.5% → 95.0%, same turns; test and Pi identical |

Implementation notes, code pointers and the run protocol for the untried candidates (H4–H9): [`docs/harness_next_steps.md`](../docs/harness_next_steps.md).

H1–H3 are tool-output filtering (spec task 7, the preferred method: it keeps the cached prefix stable because
only new tool messages change). All rules are generic: none is keyed on a tool name or a task.

## Results

### H1 + H2 (dev split, laptop) — discarded
| Run | Turns | Sessions | Valid | Overflows | Steps | Prompt tok processed | Wall s |
|---|---|---|---|---|---|---|---|
| S11 reference (`s11-ref-dev-host_20261217_125705`) | 43/122 | 2/26 | 349/388 | 4 | 477 | 160,962 | 2,014 |
| H1 + H2 (`h12-dev-host_20261217_133044`) | 41/122 | 2/26 | 459/519 | 0 | 603 | 137,339 | 1,718 |

All 4 overflows disappear and wall time falls 15%, but turns fall by 2 (rule allowed 1), all on task 126:
- S11: turn 1 loops on read-only calls (`get_watchlist`, `filter_stocks_by_price`, `get_stock_info`) until the
  20-step limit. The state never changes, so BFCL scores the turn correct; turn 3 then overflows.
- H1 + H2: the stub ends the loop after one repeat, and the model then makes state-changing calls it was never
  asked for (`fund_account`, `withdraw_funds`), so turn 1 is wrong. In turns 2–4 it loops anyway by alternating
  `get_order_details` and `get_order_history`; each call is a repeat, so every step gets the stub, and the turn ends
  at the step limit.

Lessons: (1) a shorter result does not stop a loop; the model repeats a sequence, not a single call. (2) On this
benchmark a read-only loop is "safe" for scoring, while breaking it can lead to wrong actions, so a loop breaker
must not invite new actions. Steps went up (477 → 603) because loops that used to overflow now run to the step
limit, yet wall time still fell, because each looped step adds a few tokens instead of ~1,600.

### H3: long-prose cap at 160 characters (parent S11) — kept
| Run | Turns | Sessions | Valid | Overflows | Steps | Prompt tok processed | Wall s | Prefill s | Decode s | Energy kJ | Peak RSS GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dev, S11 reference | 43/122 | 2/26 | 349/388 | 4 | 477 | 160,962 | 2,014 (laptop) | 849 | 1,134 | – | – |
| Dev, H3 (`h3-dev-host_20261217_140749`) | 44/122 | 2/26 | 390/431 | 1 | 517 | 128,655 | 1,901 (laptop) | 551 | 1,317 | – | – |
| Test, S11 (`s11-ngram-test-host_20261217_093356`) | 45/71 | 5/15 | 115/115 | 1 | – | 87,092 | 763 (laptop) | – | – | – | – |
| Test, H3 (`h3-test-host_20261217_151236`) | 45/71 | 5/15 | 160/160 | 0 | – | – | 731 (laptop) | – | – | – | – |
| Pi 7 tasks, S11 (`s11-ngram_n2`) | 22/31 | 3/7 | 49/49 | 1 | 75 | 25,009 | 1,710 | 1,227 | 461 | 11.7 | 5.56 |
| Pi 7 tasks, H3 (`h3-cap160_n3`) | 22/31 | 3/7 | 67/67 | 0 | 95 | 11,375 | **928** | **397** | 507 | **6.2** | **5.04** |

- Same turns correct on every test task as S11, on the laptop and on the Pi. Task 120 no longer overflows (still
  0/3: it loops on reads instead), and its Pi wall time drops from ~800 s to 242 s.
- Why: each `get_order_details` output falls from ~1,600 tokens to ~300 (the 8 filler paragraphs keep their first
  ~160 characters). Prefill on the Pi runs at ~20 tok/s at these depths, so every call saves about a minute, and
  every later decode step attends over a shorter context. Peak RSS falls 0.5 GiB, most likely because fewer pages of the (pre-allocated) KV cache are ever
  touched (not verified with a memory breakdown).
- Decode time rises slightly (+46 s) with more, cheaper steps (75 → 95): the routes change a little, the scores do
  not.

### H1 on top of H3 — kept (marginal)
Dev 44/122 (same as H3); test 45/71, 5/15, same turns on every task; Pi 7 tasks 928 → 919 s (−1%), prompt tokens
processed 11,375 → 10,997, 6.2 → 6.1 kJ. H3 already removed most repeated text; the gain is within run-to-run
noise. Kept because the pre-registered rule is met and it never changed a score.

### Final harness stack (S11 + H3 + H1), Pi, full test split — `results/runs/final-h13-full-test_n3`
| Run | Turns | Sessions | Valid | Overflows | Steps | Wall s | Prefill s | Decode s | Prompt tok processed | Energy kJ | Peak RSS GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S11 (`final-s11-full-test_n2`) | 45/71 | 5/15 | 95/95 | 1 | 154 | 3,025 | 1,931 | 1,060 | 42,792 | 20.5 | 5.56 |
| S11 + H3 + H1 | 45/71 | 5/15 | 113/113 | 0 | 174 | **1,823** | **689** | 1,084 | 19,263 | **12.0** | **5.02** |

Same turns on every task. Wall −40%, energy −41%. Decode is now 59% of the wall time, prefill 38%.
