# AI624 Project A1: Long-Context Tool-Calling Agent on a Raspberry Pi 5

> **Archived.** This is the status at Milestone 1. For current results see [results/lineage.md](../../results/lineage.md).

**Status report, 2026-11-26.** What the project must deliver, what is done, and what every result means.

Sources: `docs/A1_spec.txt` (verbatim A1 text from `Project_Description_AI624_2026.pdf`), the run logs under `results/`,
and `results/setup_log.md`. Every number below comes from a file in this repository; the file is named next to it.

---

## Contents

1. [The end goal](#1-the-end-goal-what-a1-asks-for)
2. [The overall picture](#2-the-overall-picture)
3. [Fixed decisions and why](#3-fixed-decisions-and-why)
4. [What is done](#4-what-is-done)
5. [Results, explained](#5-results-explained)
6. [Milestone 1 checklist](#6-milestone-1-checklist-presentation-2026-11-29)
7. [What remains](#7-what-remains)
8. [Open questions and caveats](#8-open-questions-and-caveats)
9. [File map and how to reproduce](#9-file-map-and-how-to-reproduce)

---

## 1. The end goal (what A1 asks for)

### 1.1 The application
An **on-device agent** on a Raspberry Pi 5 (8 GB) that completes multi-step tasks by calling tools. Every token is
processed on the Pi by llama.cpp / `llama-server`. One step of the agent:

```
model emits a structured tool call  ->  the tool runs locally  ->  its output is appended to the context  ->  repeat
```

Single agent, a fixed set of 20–30 tools, text only. Multi-agent systems and models served from another machine are
out of scope.

### 1.2 The approach the course requires
1. Build a deliberately **unoptimized baseline** ourselves: a 16-bit model in the most direct pipeline. The spec says it
   is "expected to be far from usable".
2. Close the gap through a **sequence of measured changes** (runtime tuning, quantization, compression, context
   management, caching). Each change goes on top of the last accepted one, forming one **improvement lineage**.
3. For every change, report:
   - (a) the measurement that motivated it;
   - (b) exactly what changed, reproducible by another group;
   - (c) the delta on **every** metric, not just the targeted one;
   - (d) why the change produced that delta (profiles, memory layout, arithmetic).
4. Changes that made things worse are still reported (if they were reasonable); only improvements stay in the final
   stack.

There are **no fixed latency targets**. Progress is judged against **our own baseline**, and "a narrative of
iterative, well-explained improvements is worth more than a single change that meets the goals". Breadth and rigor
count more than one big win.

### 1.3 The baseline (as the spec defines it)
| Setting | Value |
|---|---|
| Model | Qwen3-1.7B (or the 2–4B member of the family) in **BF16** |
| Context | **16k**, 16-bit KV cache |
| Client | **stateless**: re-sends the full conversation every turn; prompt caching **disabled** |
| Prompt | **all** tool schemas in the system prompt |
| Decoding | unconstrained (no grammar) |
| Build | default build settings |

It must be run **on the Pi, through our harness, on the held-out test split, and fully characterized before any
optimization**.

### 1.4 The benchmark
- **BFCL** (Berkeley Function Calling Leaderboard), restricted to **20–30 functions** from its multi-turn backends,
  with the backends in **long-context mode** (BFCL's `multi_turn_long_context` category).
- **TradingBot is mandatory**: in long-context mode its correct calls alone return about 11k tokens of tool output per
  task.
- **Call accuracy = per-turn accuracy.** **Session success** = the whole multi-turn task is completed.
- **At least 5 custom tasks** over the same backends, reaching **16k–32k tokens**, each with a **functional success
  check**. **At least 2** must need a detail from early in the session (the "lost in the middle" problem).
- Hold out a **test split** before optimizing; every lineage step is measured on the same split.

### 1.5 Metrics for every change
Session success, call validity, per-turn latency split into prefill / decode / tool, cold and warm time to first call,
peak memory, energy per session, thermal state (temperature + `get_throttled`). **Call validity and session success
are reported separately**, because a method can keep one and damage the other. Power is reported with every result.

**Measurement rule:** accuracy may be evaluated on a laptop with identical weights and pipeline; **latency, memory and
power must be measured on the Pi**.

### 1.6 The eight required tasks
| # | Task | Required content |
|---|---|---|
| 1 | Tool subset and long sessions | ≥5 custom 16k–32k tasks with checks, ≥2 early-detail; hold out a test split |
| 2 | Client harness | Logs per-turn tokens sent and reprocessed, prefill/decode time, tool time, call validity |
| 3 | Baseline characterization | Prefill/decode throughput at ≥3 context lengths; memory breakdown; bandwidth-bound check against measured bandwidth; per-turn and per-session wall clock; **the gap between per-turn accuracy and session success, with its cause tested by experiment** |
| 4 | Runtime and serving | Native compile, threads, core pinning; persistent server with **prompt caching**; check the chat template re-renders history identically. Optional: grammar-constrained decoding, speculative decoding |
| 5 | Quantization | ≥2 GGUF weight formats; imatrix on our traces vs generic text; KV-cache quantization checked on early-detail tasks; expected to go beyond stock llama.cpp (mixed precision, KIVI-style KV) |
| 6 | Further compression (≥1) | Structured pruning + recovery, LoRA distillation from a larger Qwen3, or AWQ/rotations folded into weights |
| 7 | Context management (≥1) | Tool-output filtering, per-turn schema retrieval, summarization, or attention sinks; re-check early-detail tasks |
| 8 | Integration | CLI or web chat over the final stack, **live demo on an unseen task**, latency split shown, cold start measured |

### 1.7 Milestones and grading
| Date | Deliverable |
|---|---|
| **2026-11-29** Presentation 1 | Tool subset, trace set, harness; **baseline characterized on the Pi** |
| 2026-12-06 Presentation 2 | Prompt caching; weight and KV-cache quantization |
| 2026-12-20 Final + demo + viva | Further compression, context management, integration, live demo |
| 2026-12-24 | Code + report |

Grading: report + code 10%, final presentation + viva 10% (individual), weekly presentations 5% + 5%. The project is
30% of the course grade.

---

## 2. The overall picture

```
        LAPTOP (development + accuracy)                           RASPBERRY PI 5 (all latency / memory / power)
 ┌───────────────────────────────────────┐                ┌──────────────────────────────────────────────────┐
 │ convert HF -> GGUF (BF16)              │   same .gguf   │ llama.cpp fork dde879bc, native A76 build         │
 │ build split + custom tasks (tasks/)    │ ─────────────► │ llama-server  (-c 16384 -t 4 -np 1 --jinja        │
 │ harness self-test (41 tasks)           │   same code    │                --cache-ram 0)                     │
 │ accuracy runs (Windows llama-server)   │ ─────────────► │        ▲  /apply-template  /completion           │
 │ cascade experiment (harness/oracle.py) │   via git      │        │                                          │
 └───────────────────────────────────────┘                │ harness/run.py ── BFCL backends (TradingBot,      │
                                                           │        │          MessageAPI), BFCL checker       │
                                                           │        ├─ pi/power_logger.py (PMIC, 5 Hz)         │
                                                           │        └─ pi/check_setup.py (governor, throttle)  │
                                                           └──────────────────────────────────────────────────┘
```

One agent step inside `harness/run.py`:
1. Render the prompt with the server's own chat template (`/apply-template`): 30 tool schemas + full history,
   thinking off.
2. Send it to `/completion` with `cache_prompt: false` (baseline).
3. Parse `<tool_call>` blocks and check validity (well-formed JSON, existing tool, schema-valid arguments).
4. Run valid calls on **BFCL's own backend classes** (long-context mode); invalid calls get an error message back.
5. Append the reply and tool outputs to the history. A reply without a call ends the user's turn.

Scoring uses **BFCL's own checker**, so nobody can say we changed the tools or the grading. A diagram is also in
`docs/architecture.drawio`.

---

## 3. Fixed decisions and why

### 3.1 Model: Qwen3-1.7B, BF16
| Item | Value |
|---|---|
| Family | Qwen3 (0.6B / 1.7B / 4B / 8B), full grouped-query attention in every layer (the spec recommends it; hybrid families like Qwen3.5 are not allowed) |
| Member | **Qwen3-1.7B**, Hugging Face `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| File | `models/Qwen3-1.7B-BF16.gguf`, 4,069,679,488 bytes, 2.03 B parameters (incl. embeddings), SHA-256 `7b147f8d…a74f` (identical on laptop and Pi) |
| Architecture | 28 layers, 8 KV heads, head dimension 128, trained context 40,960 tokens |

**Why 1.7B, not 4B (size justification, from measurement + arithmetic):**

| | Qwen3-1.7B BF16 | Qwen3-4B BF16 |
|---|---|---|
| Weights | **3,875 MiB measured** | ≈ 7.5 GiB (4.0 B params × 2 bytes) |
| KV cache @16k | **1,792 MiB measured** (112 KiB/token) | ≈ 2.25 GiB (36 layers → 144 KiB/token) |
| Total | **5.7 GiB → fits** in 8,062 MiB with 2.3 GB to spare | **≈ 9.75 GiB → does not fit** the 8 GB board |

So 1.7B is the largest Qwen3 member whose BF16 baseline fits the Pi, and it is "genuinely hard to run"
(1.45 tok/s, see §5.3), as the Track A rules want. 0.6B would be too easy (the spec says ~1B is a poor choice).

### 3.2 Tool subset: TradingBot (20) + MessageAPI (10) = 30 tools
- TradingBot is mandatory. MessageAPI is our choice: it lets tasks require sending a message that contains a detail
  found earlier, which is natural for the early-detail tasks.
- This covers **33 BFCL long-context tasks** that use only these two backends. Schemas: `tasks/tool_schemas.json`.

### 3.3 Frozen split (v2, 2026-11-22): 22 dev / 11 test BFCL tasks
- Seed 624, test fraction 1/3, **stratified** by backend group × whether the answer key needs `get_stock_info`.
- Why that second factor: one long-context `get_stock_info` output is **31,665 tokens** (Qwen's tokenizer makes each
  digit its own token). It overflows a 16k context, so tasks with and without it behave completely differently. Split
  v1 put all 5 tasks without it in the test set; v2 fixes that (dev 19/22 and test 9/11 need it).
- Test tasks: 101, 111, 113, 120, 121, 123, 130, 135, 141, 142, 146 (`tasks/bfcl_split.json`).

### 3.4 Custom long tasks: 8 (4 dev / 4 test)
Built by `tasks/build_custom_tasks.py`; checks in `tasks/custom_checks.py`. Each task is verified automatically:
the answer key passes its check, doing nothing fails it, and the full correct conversation is 16k–32k tokens.

| Task | Split | Early detail | Turns | Correct conversation | What it tests |
|---|---|---|---|---|---|
| custom_01 | test | **yes** | 6 | 17,136 tok | Buy NEPT, browse long listings, then report the first order's ID and size to Jane |
| custom_02 | test | **yes** | 6 | 16,968 tok | Fund the account, browse listings, then withdraw half of the funded amount |
| custom_03 | test | no | 8 | 22,700 tok | Portfolio review: listings, place/inspect an order, prune watchlist, cancel the order |
| custom_04 | test | no | 8 | 23,000 tok | Two orders, watchlist updates, listings, cancel one order and tell Bob |
| custom_05 | dev | **yes** | 6 | 17,058 tok | Sell AAPL, browse listings, send the sell order's ID to Alice |
| custom_06 | dev | no | 7 | 17,191 tok | Filter tech stocks by price, add matches to watchlist, set a price alert |
| custom_07 | dev | **yes** | 6 | 17,019 tok | Read the balance, browse listings, buy OMEG with 10% of that balance |
| custom_08 | dev | no | 9 | 22,821 tok | Long session: listings, a large QUAS order, funding, summary message to Jane |

Success for custom tasks = the **functional check on the final backend state**, so any correct route passes (not
just the answer key's exact calls). The test split has 2 early-detail tasks, as the spec requires.

### 3.5 Harness settings
| Decision | Why |
|---|---|
| Render with the server's template endpoint, then `/completion` | We see the exact prompt and raw output every step: needed to count tokens, judge validity ourselves, and check that history re-renders identically (Task 4) |
| Execute and score with BFCL's own code | Results match the official benchmark |
| Session success = BFCL `multi_turn_checker`; per-turn accuracy = the same checks on every turn without stopping at the first failure | The spec asks for both |
| Thinking off, greedy decoding (temperature 0), seed 624 | Repeatable runs; thinking tokens would multiply latency at ~1 tok/s. **See §8.1: the TA has since recommended thinking on.** |
| Invalid call → error message returned, turn continues | Same handling for every configuration |
| ≤ 20 model requests per user turn | Same limit as BFCL's own runner |
| Prompt overflow → session recorded as failed (`context_overflow`) | A measured failure of the baseline, not hidden |

---

## 4. What is done

| Area | Done | Evidence |
|---|---|---|
| Pi setup | OS frozen (Debian 13.7, kernel 6.18.60, 16K pages), fan fixed, bootloader updated, governor `performance` enforced automatically, PSU 5 A, `get_throttled` 0x0 | `results/setup_log.md`, `env_*.json` in each run |
| Reproducible build | llama.cpp fork `dde879bc` (= upstream b12032), native A76 build (`-mcpu=cortex-a76+crc+crypto+dotprod+noi8mm+nosve+nosme`), Release, OpenMP | `results/setup_log.md` |
| Model | BF16 GGUF converted and verified by hash on both machines | `results/setup_log.md` |
| Measurement tools | `pi/check_setup.py`, `pi/power_logger.py` (PMIC rail sum, 5 Hz), `pi/run_llama_bench.sh` | `pi/` |
| Task 1 | Tool subset, frozen split v2, 8 custom tasks with functional checks | `tasks/` |
| Task 2 | Harness: per-step tokens sent/processed/cached, prefill/decode/tool/render ms, call validity, prompt-prefix check, energy, temperature, peak memory, resume after power cuts; self-test passes on all 41 tasks | `harness/` |
| Stress test | 10 min `stress-ng`: idle 2.32 W, load 5.41 W, max 67.75 °C, no throttling | `results/setup_log.md` |
| Bandwidth | STREAM (4 threads): Copy 8,516 / Scale 8,488 / Add 8,117 / Triad 8,152 MB/s | measured on the Pi, 2026-11-22 |
| Throughput | `llama-bench` at depths 0 / 2,048 / 4,096 | `results/bench/baseline-bf16_20261122_002017/` |
| Memory | Breakdown from the server's own load log + peak RSS from the runs | §5.4 |
| Accuracy | Full test split (11 BFCL + 4 custom) on the laptop | `results/runs/baseline-bf16-host_20261122_012100/` |
| Pi baseline | 4 BFCL test tasks through the harness with power logging (+ 7 steps of a 5th) | `results/runs/baseline-bf16_20261123_212743/` |
| Gap experiment | Oracle-prefix experiment at 16k on all 71 test turns | `results/runs/oracle16k-bf16-host_20261124_210455/` |

---

## 5. Results, explained

### 5.1 Pi hardware facts that shape everything
- Cortex-A76 × 4 at 2.4 GHz, Armv8.2-A: **NEON, FP16 arithmetic and int8 dot product (`dotprod`) are present;
  i8mm, SVE and BF16 instructions are absent** (confirmed by `check_setup.py`).
- Measured memory bandwidth ≈ **8.5 GB/s** (STREAM Copy).
- Storage: microSD (SanDisk 128 GB, UHS-I). The model loads from it at about 70 MB/s, which matters for cold start.

### 5.2 Power and thermals
| Test | Mean power | Peak | Max temp | Throttled |
|---|---|---|---|---|
| Idle | 2.32 W | | | 0x0 |
| `stress-ng`, 4 cores, 10 min | 5.41 W | | 67.75 °C | 0x0 |
| `llama-bench` BF16, 83 min | 6.06 W | 9.51 W | 69.95 °C | 0x0 |
| Baseline agent runs (4 tasks, 8.8 h) | 6.17 W | | 70.5 °C | 0x0 |

The fan and power supply hold up under sustained LLM load: no run was throttled, so every number below is trustworthy.
Power is the PMIC rail sum, which under-reads wall power (it misses the 5 V USB/fan pass-through and PMIC losses). It
is consistent between runs, which is what comparisons need.

### 5.3 Throughput at three context lengths (`llama-bench`, BF16, 4 threads)
| Context depth | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|
| 0 | **1.45** | **1.15** |
| 2,048 | 1.44 | 1.03 |
| 4,096 | 1.37 | 0.90 |

Prompt 128 tokens, 32 generated, 1 repetition, F16 KV cache. Total 4,989 s, 30.2 kJ.

**What this says:**
- **Prefill is almost as slow as decode, which should not happen.** Prefill normally runs many times faster, because it
  processes a batch of tokens and reuses each weight it reads. Here batching gains nothing, so the arithmetic itself is
  the bottleneck.
- **Cause:** the A76 has no BF16 instructions, and llama.cpp's BF16 dot product (`ggml_vec_dot_bf16`) only has fast
  code for x86 (AVX) and RISC-V. **On ARM it falls back to plain scalar code.** The TA independently suspected the
  same and suggested F16, which the A76 does support in hardware, as a first improvement.
- **Decode slows as the context grows** (1.15 → 0.90 tok/s from 0 to 4k), because every generated token reads the whole
  KV cache. The partial Pi run of task 121 confirms it at deeper context: decode 1.00 → 0.67 tok/s from 3k to 9.4k
  tokens, while prefill stayed flat at 1.42–1.45 tok/s.

### 5.4 Memory breakdown (Pi, from llama-server's own load log)
| Component | Measured | Theory | |
|---|---|---|---|
| Weights (BF16, memory-mapped) | **3,875 MiB** | ≈ 3.8 GiB (spec) | 67% |
| KV cache (F16, 16,384 cells) | **1,792 MiB** (K 896 + V 896) | 2·28·8·128·2 B = 112 KiB/token × 16,384 = **1,792 MiB** | 31% |
| Compute buffer | 72 MiB | | small, thanks to flash attention |
| Output buffer | 2.3 MiB | | |
| **llama.cpp projection** | **5,739 MiB** | | |
| **Peak RSS in the real runs** | **5,801–5,810 MiB** | | +~65 MiB for code, libraries, HTTP server, tokenizer |
| Left for OS + harness | ≈ 2.3 GB of 8,062 MiB | | |

- The KV cache matches the spec's formula **to the MiB**.
- **Flash attention is already on** (`flash_attn = auto` → enabled), so it cannot be counted as an improvement later.
- At 32k the KV cache would be 3,584 MiB; with the weights that is about 7.3 GiB, which does not fit beside the OS. The
  custom tasks need up to 23k, so reaching them requires compressing weights and/or the cache (Tasks 5–6).

### 5.5 Is decode limited by memory bandwidth? (the Task 3 check)
Each decoded token must read all weights (4.06 GB) plus the KV cache filled so far.

| Depth | Bytes read per token | × decode tok/s | = bandwidth used | % of STREAM (8.5 GB/s) |
|---|---|---|---|---|
| 0 | 4.06 GB | × 1.15 | 4.66 GB/s | **55%** |
| 2,048 | 4.29 GB | × 1.03 | 4.42 GB/s | **52%** |
| 4,096 | 4.53 GB | × 0.90 | 4.05 GB/s | **48%** |

**Conclusion: the BF16 baseline is *not* bandwidth-bound.** It uses only about half the bandwidth the board can deliver.
Decode is limited by the scalar BF16 arithmetic, the same cause as the slow prefill. The bandwidth limit would allow
about 2.1 tok/s at depth 0. Once the arithmetic is fixed (F16 / quantized weights), decode should become
bandwidth-bound, as the spec predicts, and from then on smaller weights translate directly into faster decode.

### 5.6 Baseline accuracy: full test split (laptop, identical weights and pipeline)
| | BFCL test (11) | Custom test (4) | All (15) |
|---|---|---|---|
| **Session success** | 1/11 (task 130) | 0/4 | **1/15** |
| **Per-turn accuracy** | 15/43 (35%) | 12/28 (43%) | **27/71 (38%)** |
| **Call validity** | 38/38 (100%) | 1 invalid (see below) | ≈ 98% |
| Ended in context overflow | 6/11 | **4/4** | 10/15 |
| Tokens prefilled (stateless) | 272,634 | 294,303 | 566,937 |

- **The model writes well-formed calls (≈100% validity) but often the wrong ones (38% per-turn).** That is why the spec
  wants the two reported separately.
- **All 4 custom tasks hit the 16k wall** at 16.1k–16.4k tokens, as designed (they are 17k–23k-token tasks). Before
  that they were mostly on track: custom_02 got 4/6 turns and custom_04 5/8 turns right.
- **The one invalid call was the context running out, not a model error:** custom_01 had 14 tokens of room left, so
  generation stopped mid-call (`stop_type: limit`). It is counted as invalid (technically correct) and labelled
  "truncated by the context limit" in the analysis.

### 5.7 Baseline on the Pi (4 test tasks, harness, power logging)
Per the TA's guidance, the Pi characterizes the baseline on a few feasible tasks (around 10k processed tokens);
accuracy for the whole split comes from the laptop.

| Task | Steps | Tokens prefilled | Wall time | Energy | Mean power | Peak RSS | Temp start → end | Throttled |
|---|---|---|---|---|---|---|---|---|
| 101 | 1 | 3,062 | 0.59 h | 3.66 Wh (13.2 kJ) | 6.17 W | 5,801 MiB | 53 → 69 °C | 0x0 |
| 111 | 8 | 26,314 | 5.15 h | 31.81 Wh (114.5 kJ) | 6.18 W | 5,804 MiB | 66 → 71 °C | 0x0 |
| 113 | 3 | 9,351 | 1.83 h | 11.29 Wh (40.6 kJ) | 6.17 W | 5,810 MiB | 67 → 68 °C | 0x0 |
| 120 | 2 | 6,131 | 1.19 h | 7.35 Wh (26.5 kJ) | 6.17 W | 5,810 MiB | 64 → 69 °C | 0x0 |

**Cold and warm start:**
- **Cold time to first call: 2,195 s (36.6 min)** = 54 s loading 3.8 GB from the SD card + about 35 min prefilling the
  ~3k-token system prompt and 30 tool schemas.
- **Warm time to first call: about 2,130 s (35.5 min).** Before its first tool call, the agent spends 35 minutes just
  reading its instructions.

**Where the time goes (all 21 Pi steps):**
| Component | Share of step latency |
|---|---|
| **Prefill** | **97.4%** |
| Decode | 2.6% |
| Tool execution | < 0.01% (a few ms per session) |
| Template rendering | < 0.01% |

A single step took between 35.5 min and 1.96 h.

**Why prefill dominates: the stateless client.** Task 111's conversation is only 3.6k tokens at the end, but the
client re-sent it on each of its 8 steps, so the Pi prefilled **26,314 tokens: 7.3 times the conversation.** Total
prefill grows roughly with the square of the number of steps, as the spec describes. This is what prompt caching
(Task 4) removes.

**The Pi agrees exactly with the laptop.** On all 4 tasks, the Pi produced the same steps, the same calls and the same
per-turn results as the laptop, even though ARM and x86 compute slightly differently. This is the accuracy spot-check
the spec asks for, and it justifies using the laptop's accuracy for the full split.

**Time estimates check out.** Pi times were within 3–5% of the estimate from laptop token counts at 1.4 tok/s. By that
estimate the full 15-task split would take about **122 h (5 days)** on the Pi: about 56 h for the BFCL part and 66 h
for the custom part.

### 5.8 Why per-turn accuracy (38%) is far above session success (1/15): the experiment
The spec asks for this gap "with its cause tested by experiment". Three hypotheses:
- **H1, cascade:** an early mistake leaves the backend state or conversation wrong, so later turns fail.
- **H2, context:** a correct `get_stock_info` (31.7k tokens) overflows 16k, so the session dies regardless.
- **H3, per-turn weakness:** the model fails some turns even with a perfect history.

**Experiment (oracle prefix, `harness/oracle.py`).** For every turn k of every test task, the model gets the **correct
history**: the answer key's calls for turns 0..k-1, executed on the real backends, with their real outputs. It then
handles turn k alone, and the turn is scored with the same checks as the normal run. This removes cascades (H1). It
runs at the baseline's own 16k context, so turns whose correct history does not even fit are recorded separately (H2).

**Consistency checks (the experiment is trustworthy):**
- Turn 0 has an identical prompt in both runs: **15/15 agree**.
- All **27/27** turns correct in the normal run are correct again, and all **6/6** first mistakes are mistakes again. The
  setup is deterministic, so any difference comes from the history alone.

**Result: what happened to the 44 failed turns of the normal run:**
| Cause | Failed turns | Evidence |
|---|---|---|
| **H2, context too small (structural)** | **23 (52%)** | Even the **correct** history does not fit in 16k: no model could attempt these turns |
| **H1, early errors carried forward** | **9 (20%)** | Failed in the normal run, **pass with the correct history** |
| **H3, the model's own mistakes** | **8 (18%)** | Fail even with the correct history |
| Overflow inside the turn even with correct history | 4 (9%) | The correct action itself exceeds 16k |

**At session level:** with a perfect history, only **3 of the 15 tasks** (111, 113, 130) can be completed within 16k at
all; every other task needs more than 16k at some turn, **whatever the model does**. At 16k, session success is
therefore capped at 20% by context size alone. The baseline achieved 1 (task 130); the other two fail on the model's
own mistakes. When the history is correct and fits, the model passes **75%** of turns (63% BFCL, 90% custom).

Also from the prompt sizes: with the correct history, most BFCL turns after a `get_stock_info` need **35k–43k tokens**,
and several (tasks 121, 135, 141) exceed Qwen3's own **40,960-token** limit. Those turns are impossible for this model
without context management.

**What it means for the lineage:**
1. **Context size is the main cause**, not model quality → KV/weight compression (Task 5) and above all **tool-output
   filtering (Task 7)**: one 31.7k-token `get_stock_info` output is what makes most tasks impossible.
2. **Cascades are real but secondary** (20% of failures).
3. **The model's own mistakes** (18%) are where thinking mode (§8.1) or LoRA distillation (Task 6) can help.

Caveat: the answer key has no assistant text, so the oracle history is "the correct calls, their outputs, then
'Done.'". The 15/15 and 27/27 agreement suggests this did not bias the results. Full output:
`results/runs/oracle16k-bf16-host_20261124_210455/gap_analysis.txt`.

### 5.9 A finding for Task 4: the chat template breaks prompt caching
The harness checks on every step whether the new prompt extends the previous prompt + output unchanged
(`prefix_identical` in `steps.jsonl`). It is **false on every step**: Qwen3's template adds an empty `<think></think>`
block when generating, but drops it when re-rendering earlier assistant turns. With prompt caching on, the cache would
be invalidated from that point every turn. This does not matter for the stateless baseline, but must be fixed before
Task 4 can deliver its gains. The spec warns about exactly this ("rewritten history can silently invalidate the cache").

### 5.10 The baseline in one paragraph (for slides)
Qwen3-1.7B BF16 on the Pi prefills at 1.45 tok/s and decodes at 1.15 tok/s, because BF16 runs on scalar fallback code
on the A76 (decode uses only about half the memory bandwidth). It needs 5.8 GB of the 8 GB board (3.8 GiB weights,
1.75 GiB KV cache). It takes 36.6 min to reach its first tool call. 97% of each step is prefill, because the stateless
client re-reads the whole conversation (7.3× the conversation in task 111). Tasks take 0.6–5 h and 3.7–32 Wh at
about 6.2 W, with no throttling. It produces valid calls ≈100% of the time but succeeds in only 1/15 sessions; the
experiment shows over half of failed turns are unreachable in 16k even with a perfect history, 20% are cascades from
earlier mistakes, and 18% are the model's own errors.

---

## 6. Milestone 1 checklist (presentation 2026-11-29)

| Requirement | Status |
|---|---|
| Tool subset (30 tools, frozen split v2) | ✅ |
| Trace set (8 custom tasks, functional checks, 2 early-detail in test) | ✅ built and verified · ⚠️ team review pending |
| Harness (tokens, prefill/decode/tool time, validity), self-test, Pi matches laptop | ✅ |
| Throughput at ≥3 context lengths | ✅ (§5.3) |
| Memory breakdown | ✅ (§5.4) |
| Bandwidth-bound check against STREAM | ✅ (§5.5) |
| Per-turn and per-session wall clock, cold/warm start, energy, thermals on the Pi | ✅ (§5.7) |
| Gap between per-turn accuracy and session success, cause tested by experiment | ✅ (§5.8) |
| Size justification (1.7B vs 4B) | ✅ arithmetic from measured numbers (§3.1) |
| Slides | ❌ to do |
| Tables generated by a script from the logs (reproducible) | ❌ to do (`analysis/gap.py` exists for §5.8) |

---

## 7. What remains

### 7.1 Before Presentation 1 (2026-11-29)
- An analysis script that generates every table above directly from the logs.
- Slides.
- Team review of the 8 custom tasks.
- Team decision on thinking mode (§8.1).
- Commit: `results/runs/baseline-bf16_20261123_212743/`, `results/runs/baseline-bf16-host_20261122_012100/`,
  `results/runs/oracle16k-bf16-host_20261124_210455/`, `results/bench/`, `results/memory_breakdown_bf16.log`,
  `harness/`, `analysis/`, `tasks/`, `docs/`. Leave out `results/runs/dev-laptop-*` and the oracle `-sizes` / partial
  40k folders unless they are used.

### 7.2 The planned lineage (each step on top of the last accepted one)
| Step | Change | Motivating measurement | Expected effect |
|---|---|---|---|
| 1 | **BF16 → F16 weights** | Prefill ≈ decode; scalar BF16 code; decode at ~50% of bandwidth | Large prefill and decode speed-up (A76 has FP16 hardware); same memory |
| 2 | Threads / core pinning check | Task 4 requirement | Small; verify 4 threads is best |
| 3 | **Persistent server + prompt caching** + template fix (§5.9) | 97% of time is prefill; 7.3× re-processing | Each step processes only new tokens; time to first call unchanged, later steps much faster |
| 4 | Weight quantization (≥2 GGUF formats, e.g. Q8_0, Q4_K_M), imatrix on our traces vs generic text | Memory 67% weights; decode bandwidth-bound after step 1 | Less memory, faster decode; check accuracy |
| 5 | KV-cache quantization (Q8_0, then beyond stock, e.g. KIVI-style), checked on early-detail tasks | 31% of memory is KV; custom tasks need >16k | Fit 32k context; check early-detail tasks |
| 6 | Further compression: LoRA distillation from Qwen3-8B traces (leading candidate) | 18% of failures are the model's own errors | Recover accuracy lost to quantization |
| 7 | **Tool-output filtering** | 52% of failed turns are structurally blocked by 31.7k-token tool outputs | Most tasks become completable at 16k; stable cached prefix |
| 8 | Integration: CLI / llama-server web UI, live demo on an unseen task | Required | Final stack demonstrated |

Optional extras: grammar-constrained decoding (call validity is already ≈100%, so mainly a speed question), prompt-lookup
speculative decoding (tool arguments are copied from context), size selection (4B at low precision vs 1.7B at higher
precision under the same memory budget).

### 7.3 Timeline
- **Presentation 2 (2026-12-06):** steps 1–5.
- **Final (2026-12-20):** steps 6–8, demo, viva.
- **Report + code (2026-12-24).**

---

## 8. Open questions and caveats

### 8.1 Thinking mode (team decision needed)
Our harness runs with **thinking off and greedy decoding**, which the TA originally recommended. The TA has since told
all groups that non-thinking mode can announce an action ("I will now fund the account") and then end the turn without
calling the tool, and recommends **thinking on** with Qwen's sampling settings (thinking: temperature 0.6, top-p 0.95,
top-k 20; non-thinking: temperature 0.7, top-p 0.8, top-k 20).
- Likely better accuracy (would reduce H3, the 18% of failures that are the model's own).
- Costs: several hundred extra generated tokens per step at ~1 tok/s on the Pi; sampling makes runs vary between
  repeats; the template strips old thinking, which complicates prompt caching.
- Suggested path: re-run the laptop accuracy baseline with thinking on, compare with the current results, then decide
  which configuration is the official baseline and state why. Comparing thinking vs non-thinking at each quantization
  level is also a natural lineage experiment.

### 8.2 Other caveats
- **Pi run coverage:** 4 of 11 BFCL test tasks on the Pi (as the TA allows); the custom tasks were run on the laptop
  only. The partial run of task 121 is kept as extra deep-context step data.
- **zram swap** is enabled (OS default). The baseline uses 5.8 GB of 8 GB, so swap should not be touched; to be
  confirmed and decided before quantization runs, where memory numbers matter most.
- **Fan RPM reads 0** although the fan spins (the speed signal is missing). Temperature and `get_throttled` are logged
  instead.
- **Power under-reads wall power** (PMIC rail sum), consistently. It is labelled as such.
- **Oracle at 40k** (would show whether the 23 structurally blocked turns pass with enough context, i.e. how much
  context management could recover): 15 of 71 turns done, stopped by low laptop memory. Optional; resumable with
  `--out`.
- `pi/*.sh` and `pi/*.py` show as modified on the Pi only because of `chmod +x` (file-mode change, no content change).

---

## 9. File map and how to reproduce

```
docs/A1_spec.txt                 verbatim A1 spec (source of truth)
docs/archive/PROJECT_STATUS.md   this report
docs/architecture.drawio         system architecture + agent turn flow
CLAUDE.md                        project context and fixed decisions
tasks/build_bfcl_subset.py       builds the frozen split + 30 tool schemas
tasks/bfcl_split.json            split v2 (22 dev / 11 test)
tasks/tool_schemas.json          the 30 tools
tasks/build_custom_tasks.py      builds and verifies the 8 custom tasks
tasks/custom_tasks.jsonl         the custom tasks
tasks/custom_checks.py           their functional success checks
harness/run.py                   the agent loop + all metrics (laptop and Pi)
harness/server.py                llama-server client, launch, cold start, peak RSS
harness/validity.py              tool-call parsing and validity
harness/bfcl.py                  BFCL loading, execution, scoring
harness/selftest.py              replays every answer key; must print ALL OK
harness/oracle.py                cascade (oracle-prefix) experiment
analysis/gap.py                  per-turn vs session-success analysis
pi/check_setup.py                Pi environment checks (+ --fix-governor)
pi/power_logger.py               PMIC power logger and energy integration
pi/run_llama_bench.sh            llama-bench runner with power + thermal logging
results/setup_log.md             Pi bring-up record
results/bench/                   llama-bench results
results/runs/                    harness runs (steps.jsonl, sessions.jsonl, power.jsonl, server log, env, manifest)
```

**Key commands**
```bash
# self-test (no model needed): must end with ALL OK
python -m harness.selftest

# baseline on the Pi (stateless, prompt cache off, harness launches the server, power logged)
python3 -m harness.run --split bfcl-test --tag baseline-bf16 --power \
    --server-bin llama.cpp/build/bin/llama-server --model models/Qwen3-1.7B-BF16.gguf \
    --ctx 16384 --server-args "--cache-ram 0"

# same on the laptop for accuracy (Windows build)
python -m harness.run --split test --tag baseline-bf16-host \
    --server-bin external/llama-win/llama-server.exe --model models/Qwen3-1.7B-BF16.gguf \
    --ctx 16384 --server-args "--cache-ram 0"

# cascade experiment + analysis
python -m harness.oracle --split test --tag oracle16k-bf16-host \
    --server-bin external/llama-win/llama-server.exe --model models/Qwen3-1.7B-BF16.gguf --ctx 16384
python analysis/gap.py --free results/runs/baseline-bf16-host_20261122_012100 \
    --oracle results/runs/oracle16k-bf16-host_20261124_210455
```

**Pinned versions:** llama.cpp `dde879bc4f954b809892fd0d660515f42536394a` (b12032) · BFCL (gorilla)
`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` · Qwen3-1.7B HF revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` ·
Raspberry Pi OS (Debian 13.7), kernel `6.18.60+rpt-rpi-2712`, governor `performance`.
