# Live demo (Task 8)

The spec asks for the final stack, run live on the Pi, on a task outside the trace set, with turn latency
decomposed and cold start measured.

## Demo tasks: outside the trace set, frozen

- **Where:** `tasks/demo_tasks.jsonl`, built and checked by `tasks/build_demo_tasks.py`. Each task's functional
  check is in `tasks/custom_checks.py`.
- **Why they are new:** all 33 BFCL tasks that use our 30 tools are already in the dev or test split, and so are
  all 8 custom tasks.
- **When they were made:** written 2026-12-19, after the final stack was chosen.
- **Kept out of the splits:** they load only with `--split demo` or by id, never with `dev` or `test`.
- **Rule:** never tune anything on them. A rehearsal only checks that the demo runs.

| Task | What the user asks | Detail needed from early in the session | Answer-key context |
|---|---|---|---|
| demo_01 | Remove OMEG from the watchlist, buy 15 TSLA, cancel the order, message Bob the order ID | the order ID from turn 4 | 11.6k tokens |
| demo_02 | Read the balance, filter 4 stocks by price, add the matches to the watchlist, buy SYNX with 5% of the balance | the balance from turn 1 | 9.2k tokens |
| demo_03 | Show sent messages, search messages for "XTC", buy 30 NEPT, message Alice, count messages | none | 7.7k tokens |

## How to run it on the Pi

The defaults are the final stack: Q8_0 weights, 3 threads, FA off, q8_0 K cache, n-gram speculative decoding,
compaction, answer cap (H10: it also completes a call that follows prose), string cap, text dedup, and the H6
snapshot.

```
python3 -m harness.demo --task demo_01 --power
python3 -m harness.demo --free --power      # type your own requests; an empty line ends the session
```

**Before going live:** set the governor to `performance`, make sure `get_throttled` reads 0x0, and make sure no
other llama-server is running.

**The snapshot file:** it is in `cache/slots/` and is keyed by model, build, server args and the system prompt.
The first ever run builds it, which takes one prefill of about 3k tokens. Every later run restores it. To show a
true cold start, run once beforehand so the file exists on storage.

## What the screen shows

- **Every step:** new versus cached prompt tokens and prefill time; generated tokens, decode time and decode
  tok/s; tool time; context size; SoC temperature.
- **Every call:** whether it is valid, and how many characters the tool output had raw versus how many the model
  saw.
- **Every turn:** the latency the user feels, from request to answer, split into prefill, decode, tool and
  client/HTTP time.
- **End of session:** the functional check, per-turn correctness, time to first call (cold and warm), energy,
  peak RSS and `get_throttled`.

Each run is also logged like a harness run, in `results/runs/demo-<task>_<time>/`.

## Laptop rehearsal (2026-12-19, Arc GPU, final stack + H6)

These timings are not representative. A test-split run was sharing the GPU at the same time.

| Task | Result | Turns correct | What went wrong |
|---|---|---|---|
| demo_01 | failed | 4/6 | Turn 4: placed the order without looking up the symbol (BFCL marks the turn wrong). Turn 6: sent to `receiver_id='bob'` without calling `get_user_id`. |
| demo_02 | failed | 4/6 | Turn 1: asked for a login instead of calling `get_account_info`. Turn 6: called `fund_account(5)`, then bought 100 SYNX instead of 14. |
| demo_03 | failed | 3/6 | Turn 5: prose came before a call, and the S10 answer cap cut the call (see H10 in `results/harness_improvements.md`). After that, 19 unclosed calls until the step limit. |

**Pi rehearsal of demo_01 (2026-12-19 22:31, `results/runs/demo-demo_01_20261219_223109`):** same calls and same
failure as on the laptop (4/6 turns). Cold start was 11.4 s from process start to first call, with model and snapshot in
the page cache. Wall 98.2 s: prefill 23.6 s, decode 74.2 s. Energy 633 J at 6.44 W mean, peak RSS 4.88 GiB, 49 → 62 °C,
0x0. Turn latency ranged from 8.0 to 20.9 s.

0/3 session success matches what the test split predicts (5/15). The demo shows the pipeline and how it fails. It
does not show a model that always succeeds.

## Pi recordings with the final stack (H10 included), 2026-12-20

These were recorded through the live dashboard (`dashboard/live_server.py`, target Pi). They are the replay
fallback. Older recordings in `dashboard/recordings/` from before 02:50 were made without H10.

| Recording | Run folder | Turns | Wall | Cold start | What to point out |
|---|---|---|---|---|---|
| `pi-demo_01_20261220_025459.jsonl` | `live-demo_01_20261220_025501` | 4/6 | 99.5 s | 11.6 s | Turn 4: no symbol lookup. Turn 6: `receiver_id='bob'` without `get_user_id`, so the message fails. |
| `pi-demo_02_20261220_025659.jsonl` | `live-demo_02_20261220_025701` | 4/6 | 123.2 s | 18.9 s | Turn 1 asks for a login instead of calling `get_account_info`. Turn 6 funds $5 and buys 100 SYNX instead of 14. |
| `pi-demo_03_20261220_025930.jsonl` | `live-demo_03_20261220_025932` | 3/6 | 202.5 s | 10.2 s | Turn 3 repeats `search_messages` 20 times until the step limit. BFCL still scores it correct, because a read-only loop changes no state (the H2 lesson). Turn 5: `receiver_id='Alice'` without `get_user_id`. |

**H10 in these runs:** it never fired. 25/25 calls were valid and 0 were unclosed. On the Pi, demo_03 took a
different route from the laptop rehearsal: in turn 5 it answered in prose instead of writing prose followed by a
call.

**Common failure:** every demo task fails at least once the same way: the model sends a name ("bob", "Alice") as
the user ID instead of looking it up with `get_user_id`.
