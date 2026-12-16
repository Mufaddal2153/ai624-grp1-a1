# S5b pre-registration (written 2026-12-16, before any S5b run on the test split)

**Step:** S5b = S5a + list cap (`--compact-outputs --compact-lists 32`), on top of S5a.

**Motivation (dev only):** S5a dev run `s5a-compact-dev-host_20261216_133524`: all 6 remaining overflows come from
long string lists (`get_watchlist` 126k chars over 18 calls, `get_available_stocks` 113k over 16 calls), which S5a
does not compact. Oracle sizes on dev: S5a leaves 8 turns over 16k (all custom, max 22.6k).

**Cap choice (dev only, `analysis/cap_check.py`, oracle sizes):**
- caps 8/16/32/64: 0 answer-key values hidden; caps 4 and 3 hide 7 and 10 (checker works). Every needed item sits
  in the first 5 list entries (BFCL long-context mode puts real entries first, padding after).
- dev max prompt (oracle): cap 16 7.05k, cap 32 7.31k, cap 64 7.83k; 0 turns over 16k for all three.
- **cap = 32**: ~6x the deepest needed position on dev; going lower saves < 300 tokens.

**Comparison run:** S5a re-run on test with `--cold-task-start` (same flag as S5b), so both are order-independent.
Both on host, Q8_0, 16k, 4 threads, `--cache-prompt --append-prompt --server-args "--cache-ram 0"`, sharded.

**Amended 2026-12-16, still before any S5b test run:** host accuracy moved to the Arc GPU (official Vulkan build of
the same llama.cpp commit, `-ngl 99`), sequential, because it is ~5x faster and GPU sharding gave no speed-up.
The S5a reference is therefore `s5a-gpu-test-host_20261216_194730` (4/15 sessions, 35/71 turns), which matches the
CPU S5a run on all 15 tasks (per-turn scores and session results). S5b test runs with the identical command plus
`--compact-lists 32`. The keep rule below is unchanged.

**Keep rule (decided now, applied unchanged to the test result):**
S5b is **kept** if, on the 15-task frozen test split, compared with the S5a cold re-run:
1. sessions ok(S5b) >= sessions ok(S5a), and
2. correct turns(S5b) >= correct turns(S5a), and
3. early-detail custom tasks 01 and 02: no turn correct under S5a is incorrect under S5b.

Otherwise S5b is **discarded** (stays in the lineage table) and S5a remains the last accepted step.
Reported regardless, not part of the rule: call validity, overflows, prompt tokens processed, generated tokens,
BFCL vs custom split, and the cap check on the test answer keys (computed after the run, report only).
Latency / energy / memory come from the Pi run of the kept config.
