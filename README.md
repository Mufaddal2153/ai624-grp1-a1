# Long-Context Tool-Calling Agent on a Raspberry Pi 5

AI624 AI on Edge Devices, LUMS, Fall 2026. Project A1, Group 1.

Amna Fiaz (25280106), Mufaddal Hatim (25280084), Muhammad Zaid Iftikhar (25280039), Muhammad Sami Ul Basit (25280025)

An agent that completes multi-step [BFCL](https://github.com/ShishirPatil/gorilla) tasks by calling tools, with every
token processed on an 8 GB Raspberry Pi 5. It runs Qwen3-1.7B through llama.cpp and offers 30 tools (20 TradingBot,
10 MessageAPI) in BFCL's long-context mode. We started from an unoptimized 16-bit baseline and changed one thing at a
time, measuring each change and keeping or rejecting it.

## Contents

- [Results](#results)
- [Full experiment record](#full-experiment-record): [timeline](#timeline), [every step at a glance](#every-step-at-a-glance),
  [starting point](#starting-point), [baseline](#baseline-characterization-s0),
  [model and runtime steps](#model-and-runtime-steps), [harness steps](#harness-steps),
  [final system and demo recording](#final-system), [not done](#not-done-and-open-points), [lessons](#lessons)
- [Repository layout](#repository-layout)
- [Versions and settings](#versions-and-settings)
- [Setup](#setup)
- [Run the agent](#run-the-agent)
- [Reproduce the reported results](#reproduce-the-reported-results)
- [Logs](#logs)

## Results

| Metric | Task set | Baseline | Final |
|---|---|---|---|
| Wall time | 5 tasks, Pi | 66,017 s | 953 s (69.3× faster) |
| Energy | 5 tasks, Pi | 402.3 kJ | 6.4 kJ (63.0× lower) |
| Peak resident memory | 5 tasks, Pi | 5.67 GiB | 5.41 GiB |
| Turn accuracy | 15-task test split | 27/71 | 45/71 |
| Session success | 15-task test split | 1/15 | 5/15 |
| Context overflows | 15-task test split | 10 | 0 |
| Valid calls | 15-task test split | 57/58 | 144/144 |

The baseline ran on the Pi on five test tasks only (101, 111, 113, 120, 130), which took 18.3 hours. Its accuracy on
the full split was measured on a laptop with the same weights and client. The final system ran the full split on the Pi.
Some design decisions used test-split results, so the accuracy may be optimistic for unseen tasks.

- Report: [report.pdf](report.pdf), source in [report/](report/main.tex)
- Every step, with its motivation, change, effect and explanation: [results/lineage.md](results/lineage.md)
- Slides: [docs/final_presentation/final_presentation.pdf](docs/final_presentation/final_presentation.pdf)

## Full experiment record

This section lists every experiment of the project in the order it was run: what was measured first, what was
changed, when, what happened on every metric, and whether the change was kept. Rejected experiments are included
with their numbers. The source of every number is [results/lineage.md](results/lineage.md), which is generated from
the run logs; the figures are drawn by [analysis/readme_figures.py](analysis/readme_figures.py) and
[analysis/pareto.py](analysis/pareto.py).

### How to read the record

**Step names.** `S` steps change the model or the runtime, or were made before the harness category was opened.
`H` steps change only what the client sends to the model. The numbers are the order in which steps were planned,
not the order in which they ran; the tables below are in run order.

**Task sets.**

| Name | Tasks | Turns | Used for |
|---|---|---|---|
| Dev | 22 BFCL + 4 custom = 26 | 122 | Choosing thresholds and designing steps (laptop only) |
| Test-15 | 11 BFCL + 4 custom = 15 | 71 | Accuracy of every step (laptop), full-split Pi runs from S8 on |
| Pi-5 | BFCL 101, 111, 113, 120, 130 | 17 | Cost of every step on the Pi; the only tasks the baseline finished on the Pi |
| Pi-7 | Pi-5 + custom 01 and 03 | 31 | Keep or reject decisions on cost from S5a on |
| Pi-4 | 135, 142, custom 02 and 04 | 23 | Paired check of H6 |
| Demo | 3 new six-turn tasks | 18 | Live demo only; never used for a decision |

The split was frozen in `tasks/bfcl_split.json` (seed 624) before any optimization. All 33 BFCL tasks that use only
our 30 tools are in it. The 8 custom tasks have answer-key histories of 16,968 to 23,000 tokens; two per split need
a detail from the start of the session.

**Where each number comes from.** Latency, energy, memory and temperature are always measured on the Pi. Accuracy
on the full test split comes from a laptop running the same GGUF file, the same client and the same llama.cpp
commit. The two were compared on every task both ran: across 25 Pi runs and 178 task pairs, per-turn correctness
is identical in 178 of 178, the error type in 177 of 178 and the exact sequence of calls in 155 of 178. The laptop
is therefore a reliable source for scores, but not for the exact path an agent takes.

**Metrics.** A *turn* is one user request; a *step* is one model request inside a turn. Turn accuracy is the share
of turns that pass BFCL's checks (or our functional check for custom tasks). A session succeeds only if every turn
does; a context overflow always counts as a failure. Validity is well-formed calls to existing tools with
schema-valid arguments, reported separately from success. Energy is the sum of voltage times current over the Pi's
power-management rails, which reads below wall power by a constant share.

**Decision rules.** From S4 on, the rule for keeping a step was written down before the run
([results/overnight_preregistration.md](results/overnight_preregistration.md),
[results/s5b_preregistration.md](results/s5b_preregistration.md)). Where a rule turned out to be flawed (S4) the
record says so.

### Timeline

| Date | What happened |
|---|---|
| 2026-11-06 to 11-09 | Pi set up, fan and bootloader fixed, OS frozen, llama.cpp built on the Pi, BF16 model converted, 10-minute stress test |
| 2026-11-08 | Tool subset chosen: TradingBot (20) + MessageAPI (10) |
| 2026-11-22 | Test split frozen (v2). Baseline accuracy on the laptop; baseline benchmark on the Pi |
| 2026-11-23 to 11-27 | Baseline on the Pi, 5 tasks, 18.3 hours. Oracle-history failure analysis. First STREAM run |
| 2026-12-05 | S1 (F16), S2 (prompt caching), S3 (Q8_0) on the Pi and the laptop |
| 2026-12-06 | S2a (append-only prompts) |
| 2026-12-16, day | OS and models moved from microSD to a USB 3.0 drive. Power-supply fault found and fixed. "Night 0" benchmarks: threads, pinning, flash attention, cache formats, 32k context, STREAM again. S5a and S5b designed on the dev split |
| 2026-12-16, night | "Night 1" on the Pi: S4 (3 threads), S4b (flash attention off), S5a, S5b |
| 2026-12-17, 04:00 to 11:00 | "Night 2": S8, first full test split on the Pi, S9, S9b, S7, S10, S11, full split with S11 |
| 2026-12-17, 13:00 to 17:00 | Harness category: H1+H2 (rejected), H3, H1, full split with H3 + H1 |
| 2026-12-19 | Demo tasks written. H6 (system-prompt snapshot). Demo rehearsals |
| 2026-12-20 | H10. Final full split on the Pi. AWQ plan written (not run) |

### Every step at a glance

![Wall time of every step on the Pi, with test accuracy](results/plots/readme_steps_wall_time.png)

![Energy of every step on the Pi, with test accuracy](results/plots/readme_steps_energy.png)

Bars: the 5 Pi tasks, warm server. Labels: turns right on the 15-task test split (laptop). Wall time rises at S5a
because sessions that used to stop at their first overflow now run to the end; H6 and H10 are higher than H1 only
because task 120 took a longer route (explained under H6 and in the final run).

| Step | What changed | Category | Problem it targets | Date | Verdict |
|---|---|---|---|---|---|
| S0 | Baseline: BF16 weights, stateless client, no cache | | | 11-22 to 11-27 | reference |
| S1 | BF16 → F16 weights | model | speed | 12-05 | kept |
| S2 | Persistent server with prompt caching | runtime | speed | 12-05 | kept |
| S3 | Q8_0 weights | model | speed, memory | 12-05 | kept |
| S2a | Append-only prompts (cache fix) | harness | speed (cache reuse) | 12-06 | kept for correctness |
| S4 | 3 threads instead of 4, no pinning | runtime | speed, energy | 12-16 | kept |
| S4b | Flash attention off | runtime | speed | 12-16 | kept |
| — | 8-bit K+V cache, 8-bit K + 4-bit V, 32k context (bench only) | runtime | memory, overflow | 12-16 | not adopted |
| S5a | Number lists summarized | harness | overflow, accuracy | 12-16 | kept |
| S5b | Long lists capped at 32 items | harness | overflow, accuracy | 12-16/17 | kept |
| S8 | 8-bit K cache, V stays 16-bit | runtime | memory | 12-17 | kept |
| S9 | LoRA distillation from Qwen3-8B, 2 epochs | model | accuracy | 12-17 | **rejected** |
| S9b | Same LoRA, 1 epoch | model | accuracy | 12-17 | **rejected** |
| S7 | Q4_K_M weights: plain, imatrix on own traces, imatrix on wikitext | model | speed, memory | 12-17 | **rejected** |
| S10 | Final answers capped at 48 tokens | harness | speed | 12-17 | kept |
| S11 | N-gram (prompt-lookup) speculative decoding | runtime | speed | 12-17 | kept |
| H1+H2 | Repeated-text dedup + repeated-call stub | harness | overflow, speed | 12-17 | **rejected** |
| H3 | Long prose capped at 160 characters | harness | overflow, speed | 12-17 | kept |
| H1 | Repeated-text dedup alone, on top of H3 | harness | speed | 12-17 | kept, marginal |
| H6 | System-prompt KV snapshot | harness | cold start | 12-19 | kept |
| H10 | Answer cap also continues a call that follows prose | harness | validity | 12-20 | kept (fix) |

**Pi, 5 tasks, every metric.** S0 to S4b ran with the server kept warm between tasks.

| Step | Sessions | Turns | Valid calls | Overflows | Steps | Wall s | Prefill s | Decode s | Decode tok/s | Prompt tok processed | Prompt tok cached | Generated tok | Energy kJ | Mean W | Peak RSS GiB | Tmax °C | Throttled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 1/5 | 7/17 | 15/15 | 3 | 24 | 66,017 | 64,475 | 1,541 | 0.90 | 92,952 | 0 | 1,380 | 402.3 | 6.09 | 5.67 | 71.6 | 0x0 |
| S1 | 1/5 | 7/17 | 15/15 | 3 | 24 | 3,939 | 3,180 | 758 | 1.82 | 92,952 | 0 | 1,380 | 31.8 | 8.07 | 5.65 | 79.8 | 0x0 |
| S2 | 1/5 | 7/17 | 15/15 | 3 | 24 | 1,190 | 433 | 756 | 1.82 | 9,833 | 83,119 | 1,380 | 8.0 | 6.69 | 5.66 | 79.8 | 0x0 |
| S3 | 1/5 | 7/17 | 17/17 | 2 | 29 | 1,236 | 497 | 738 | 2.37 | 11,918 | 102,036 | 1,745 | 7.8 | 6.30 | 5.13 | 76.5 | 0x0 |
| S2a | 1/5 | 7/17 | 16/16 | 3 | 25 | 1,333 | 515 | 817 | 2.07 | 10,046 | 93,537 | 1,693 | 8.3 | 6.27 | 5.28 | 76.0 | 0x0 |
| S4 | 1/5 | 7/17 | 16/16 | 3 | 25 | 1,313 | 529 | 780 | 2.17 | 10,044 | 93,535 | 1,692 | 8.0 | 6.11 | 5.28 | 72.7 | 0x0 |
| S4b | 1/5 | 7/17 | 16/16 | 3 | 25 | 750 | 363 | 385 | 4.38 | 10,044 | 93,483 | 1,688 | 5.0 | 6.69 | 5.58 | 71.0 | 0x0 |
| S5a | 2/5 | 9/17 | 27/27 | 1 | 40 | 1,487 | 969 | 511 | 4.39 | 20,818 | 181,598 | 2,240 | 10.2 | 6.83 | 5.85 | 70.5 | 0x0 |
| S5b | 2/5 | 9/17 | 31/31 | 1 | 44 | 1,377 | 933 | 441 | 4.61 | 18,387 | 197,429 | 2,035 | 9.4 | 6.84 | 5.96 | 70.0 | 0x0 |
| S8 | 2/5 | 9/17 | 31/31 | 1 | 44 | 1,412 | 952 | 452 | 4.53 | 18,387 | 197,501 | 2,046 | 9.5 | 6.74 | 5.55 | 70.0 | 0x0 |
| S7 (rejected) | 0/5 | 1/17 | 247/250 | 0 | 251 | 3,276 | 1,808 | 1,392 | 4.78 | 30,338 | 2,033,725 | 6,656 | 21.3 | 6.50 | 4.12 | 70.0 | 0x0 |
| S10 | 2/5 | 9/17 | 49/49 | 1 | 61 | 1,380 | 977 | 389 | 4.59 | 18,953 | 267,143 | 1,786 | 9.3 | 6.74 | 5.55 | 70.0 | 0x0 |
| S11 | 2/5 | 9/17 | 31/31 | 1 | 44 | 1,217 | 952 | 253 | 5.61 | 18,392 | 195,091 | 1,418 | 8.4 | 6.88 | 5.56 | 69.4 | 0x0 |
| H3 + H1 (full-split run) | 2/5 | 9/17 | 49/49 | 0 | 65 | 591 | 271 | 303 | 6.39 | 8,070 | 272,503 | 1,933 | 3.9 | 6.66 | 5.00 | 70.0 | 0x0 |
| Final: + H6 + H10 (full-split run) | 2/5 | 9/17 | 77/77 | 0 | 90 | 953 | 549 | 378 | 6.58 | 10,658 | 591,253 | 2,488 | 6.4 | 6.70 | 5.41 | 70.5 | 0x0 |

**Test split on the laptop, 15 tasks.**

| Config | Sessions | Turns | Valid calls | Overflows | Prompt tok processed | Generated tok |
|---|---|---|---|---|---|---|
| S0 BF16, stateless | 1/15 | 27/71 | 57/58 | 10 | 566,937 | 10,641 |
| S1 F16, stateless | 1/15 | 27/71 | 56/57 | 10 | 564,722 | 10,266 |
| S2 F16 + cache | 1/15 | 27/71 | 56/57 | 10 | 83,000 | 10,710 |
| S3 Q8_0, stateless | 1/15 | 27/71 | 59/59 | 9 | 573,607 | 11,132 |
| S2a Q8_0 + cache + append (also the laptop twin of S4 and S4b) | 1/15 | 27/71 | 54/54 | 10 | 76,469 | 9,055 |
| S5a number compaction | 4/15 | 35/71 | 72/72 | 5 | 95,764 | 11,379 |
| S5b list cap 32 (also the twin of S8) | 5/15 | 45/71 | 96/96 | 1 | 83,899 | 12,962 |
| S9 LoRA, 2 epochs (rejected) | 3/15 | 39/71 | 160/160 | 4 | 116,165 | 13,991 |
| S9b LoRA, 1 epoch (rejected) | 4/15 | 40/71 | 78/78 | 0 | 70,270 | 14,227 |
| S7 Q4_K_M plain (rejected) | 3/15 | 37/71 | 277/279 | 3 | 118,160 | 16,413 |
| S7 Q4_K_M, imatrix on own traces (rejected) | 5/15 | 39/71 | 225/226 | 3 | 118,729 | 15,897 |
| S7 Q4_K_M, imatrix on wikitext-2 (rejected) | 3/15 | 39/71 | 206/206 | 3 | 113,578 | 15,072 |
| S10 answer cap 48 | 5/15 | 45/71 | 115/115 | 1 | 87,093 | 5,996 |
| S11 n-gram speculation | 5/15 | 45/71 | 115/115 | 1 | 87,092 | 5,989 |
| H3 prose cap 160 | 5/15 | 45/71 | 160/160 | 0 | 68,321 | 6,996 |
| H3 + H1 | 5/15 | 45/71 | 160/160 | 0 | 67,565 | 6,989 |
| H6 snapshot | 5/15 | 45/71 | 160/160 | 0 | 22,475 | 6,989 |
| H10 call fix | 5/15 | 45/71 | 160/160 | 0 | 67,565 | 6,989 |

![Accuracy on the test split for every configuration](results/plots/readme_accuracy.png)

Accuracy moved in only two steps, S5a and S5b. Every speed step left the scores unchanged, and all three attempts to
change the weights for accuracy or size (S9, S9b, S7) lowered them.

![Prefill and decode time after each step](results/plots/readme_time_split.png)

![Accuracy against wall time on the Pi](results/plots/pareto_wall.png)

![Accuracy against energy on the Pi](results/plots/pareto_energy.png)

S0 to S4b move left only (cost falls, accuracy constant). S5a and S5b move up. S10 to H1 move left again. S7 is
the only step that is worse on both axes. The best point is H3/H1: 593 s and 3.95 kJ at 45/71. Energy per correct
turn on the 5 Pi tasks fell from 57.5 kJ to 0.70 kJ.

### Starting point

**Model and size.** The project fixes the Qwen3 family. Qwen3-1.7B has 28 layers, 8 key/value heads and a head
dimension of 128, so its 16-bit KV cache costs 2 × 28 × 8 × 128 × 2 bytes = 112 KiB per token, 1.75 GiB at 16k
tokens. With 3.8 GiB of BF16 weights the baseline needs 5.7 GiB. The same arithmetic gives about 9.75 GiB for
Qwen3-4B against 7.87 GiB of usable memory, so a 4B 16-bit baseline cannot be loaded and was not attempted. 0.6B
fits easily and would not stress the device. 1.7B is therefore the largest member whose 16-bit baseline fits.

**Tools and tasks.** TradingBot is mandatory; MessageAPI was added as a second backend (team decision,
2026-11-08). In long-context mode one `get_stock_info` output is 31,665 Qwen3 tokens (digits tokenize one per token)
and one `get_transaction_history` output is 49,314, so a single tool result can exceed the whole 16k context. 28 of
the 33 BFCL tasks need `get_stock_info`.

**Baseline configuration (S0).** BF16 weights, 16,384-token context, 16-bit KV cache, 4 threads, llama.cpp default
build, all 30 tool schemas in the system prompt, unconstrained sampling at temperature 0, a stateless client that
re-sends the whole history on every step, and `cache_prompt: false`.

**Hardware checks before any number was trusted.** Fan and bootloader fixed and a 10-minute stress test passed
(2026-11-09). On 2026-12-16 `get_throttled` read `0x50000` with 4.84 V on the 5 V rail: the power supply in use was
not the official one. After switching to the official 27 W supply a 10-minute `stress-ng` run held 5.08 to 5.12 V,
65 °C and `0x0`. Every reported run has `get_throttled` = `0x0`. The governor resets to `ondemand` on reboot and is
set to `performance` before each run.

**Storage.** Runs up to 2026-12-06 loaded models from the microSD card (about 70 MB/s). From 2026-12-16 the OS and
models are on a USB 3.0 flash drive (175 to 200 MB/s). On the same configuration, cold time to first call went from
120.6 s to 109.8 s. Storage affects only model loading; about 86 s of that cold start was prefill of the system
prompt, which H6 later removed. Cold-start numbers must be compared within the same storage.

### Baseline characterization (S0)

![Baseline benchmarks and failure causes](results/plots/readme_baseline.png)

**Throughput at three context depths** (llama-bench on the Pi, 4 threads, 16-bit cache, prefill of 128 tokens and
decode of 32):

| Weights | File | Prefill tok/s at 0 / 2,048 / 4,096 | Decode tok/s at 0 / 2,048 / 4,096 | Bytes read per second at decode | Mean W |
|---|---|---|---|---|---|
| BF16 | 4.06 GB | 1.45 / 1.44 / 1.37 | 1.15 / 1.03 / 0.90 | 4.7 GB/s | 6.06 |
| F16 | 4.06 GB | 38.58 / 28.69 / 23.43 | 3.39 / 2.54 / 1.86 | 13.8 GB/s | 7.70 |
| Q8_0 | 2.16 GB | 45.09 / 32.54 / 25.86 | 6.33 / 3.85 / 2.51 | 13.7 GB/s | 6.86 |

**Memory at 16k context** (llama-server breakdown):

| Weights | Total MiB | Model | KV cache | Compute |
|---|---|---|---|---|
| BF16 and F16 | 5,739 | 3,875 | 1,792 | 72 |
| Q8_0 | 2,179 + 1,743 repacked copy | 315 mapped + 1,743 | 1,792 | 72 |

The measured KV allocation (1,792 MiB) matches the 112 KiB/token formula exactly.

**Is decode limited by memory bandwidth?** Bytes read per second = file size × decode tok/s. F16 and Q8_0 reach
almost the same value (13.8 and 13.7 GB/s) although Q8_0 does different arithmetic, which is what a memory limit
looks like. BF16 reaches only 4.7 GB/s, so the baseline's decode was limited by compute, not memory (the cause is in
S1). The independent check is inconclusive: STREAM reported 8.5 GB/s with the first build and, with an optimized
build, about 7 to 8.5 GB/s on four threads and 9 to 12 GB/s on one, all below what decode achieves. STREAM writes as
well as reads, and decode mostly reads, so the two are not directly comparable. We report this as an open point and
do not claim a measured bandwidth ceiling.

**Wall clock.** The 5 Pi tasks took 66,017 s (18 h 20 min) and 402.3 kJ; 98% of that was prefill, because every step
re-processed the whole history. Tasks took 0.6 to 9.6 hours each (mean 3.7, median 1.8). Cold time to first call was
2,171 to 2,195 s (36 minutes). The other 10 test tasks were not run on the Pi: from their token counts on the laptop
and the baseline's measured rates, they would take about 94 more hours. Their accuracy comes from the laptop, which
the specification permits with identical weights and pipeline. Pi-5 contains no custom long task, so the speed-up
on it should not be extrapolated to the full split.

**Accuracy.** 27/71 turns, 1/15 sessions, 57/58 valid calls (the one invalid call was cut by the context limit),
10 sessions ending in a context overflow.

**Why sessions fail: tested by experiment.** Each of the 71 test turns was replayed with the answer key's calls and
their real outputs as history (an *oracle history*), so the model starts every turn from a correct state. Of the 44
turns the baseline failed:

| Outcome with the oracle history | Meaning | Turns |
|---|---|---|
| The history alone is longer than 16k tokens | The context limit, whatever the model does | 23 |
| The turn passes | It failed only because of an earlier error or overflow | 9 |
| The turn fails again | A wrong decision by the model | 8 |
| The turn overflows while running | A tool output that is too large | 4 |

All 27 turns that passed originally passed again. Only 3 of the 15 tasks fit in 16k from start to end, with a
largest prompt of 42,979 tokens. So the gap between single-turn accuracy and session success was mostly the context
window, not model decisions. This is what set the priority on tool-output size (S5a, S5b) over weight compression.

### Model and runtime steps

#### S1. BF16 → F16 weights. Kept (2026-12-05)

- **Why.** BF16 prefill ran at 1.45 tok/s and decode read only 4.7 GB/s.
- **Change.** The same checkpoint converted with `convert_hf_to_gguf.py --outtype f16`. Same file size, same flags.
- **Result (Pi-5).** Wall 66,017 → 3,939 s (16.8× less), prefill 64,475 → 3,180 s (20.3×), decode 1,541 → 758 s
  (2.0×), energy 402.3 → 31.8 kJ (12.7×). Same steps, same calls, same scores. Mean power 6.09 → 8.07 W and
  maximum temperature 71.6 → 79.8 °C, not throttled. Cold first call 2,171–2,195 s → 117–148 s. Laptop: 27/71 and
  1/15 as before.
- **Explanation.** The Cortex-A76 has 16-bit float SIMD instructions but no BF16 instructions, so every BF16 weight
  was converted to 32-bit in software before use. F16 uses the native kernels.
- **Open.** F16 has a smaller exponent range than BF16. Counting out-of-range weights and a KL-divergence check
  against BF16 logits were planned and not done; scores and outputs on the Pi were identical.

#### S2. Persistent server with prompt caching. Kept (2026-12-05)

- **Why.** After S1, 81% of the wall time was still prefill, and tokens processed grow quadratically with the number
  of steps when the client re-sends everything.
- **Change.** One llama-server process for all tasks; requests send `cache_prompt: true` and a fixed slot.
- **Result (Pi-5).** Wall 3,939 → 1,190 s (−70%), prefill 3,180 → 433 s (−86%), prompt tokens processed 92,952 →
  9,833, energy 31.8 → 8.0 kJ (−75%). All 24 steps produce byte-identical output to S1. Mean power falls to 6.69 W
  because the work is now mostly decode (64% of the time), which is limited by memory and draws less power.
- **Explanation.** Each step prefills only the new tokens. The system prompt (about 3,000 tokens) stays cached between tasks,
  so the warm time to first call is 108–110 s for the first task of a run and 16–29 s for later ones.
- **Defect found.** The cached prefix diverged on 19 of 19 later steps, and 34% of the processed tokens were
  avoidable. Fixed in S2a.

#### S3. Q8_0 weights. Kept (2026-12-05)

- **Why.** Decode was now 64% of the time, and decode speed follows the bytes read per token.
- **Change.** `llama-quantize … Q8_0` from the F16 file, no importance matrix.
- **Result (Pi-5).** Benchmark: decode 3.39 → 6.33 tok/s on an empty context (1.86×), prefill 1.17× faster. Session
  decode 1.82 → 2.37 tok/s. Peak memory 5.66 → 5.13 GiB. Wall time barely moved (1,190 → 1,236 s) and energy fell
  2%. Laptop: 27/71, 1/15, validity 59/59.
- **Why the wall time did not fall.** One task changed route. On task 120, with an identical prompt, F16 called
  `get_stock_info` (which overflows and ends the session after 128 s) and Q8_0 called `place_order`, so the session
  ran on for 453 s. On the four tasks with the same route, wall time fell 26% (1,063 → 782 s) and energy 30%. The
  laptop takes the same route with Q8_0, so the flip comes from rounding at a near-tie, not from ARM kernels.
- **Explanation.** Halving the bytes doubles empty-context decode at the same 13.7 GB/s. At 4,096 tokens the gain is
  1.34×, because attention over the unchanged 16-bit cache takes a growing share. Memory falls by only 0.53 GiB
  although the file is 1.77 GiB smaller: llama.cpp keeps a repacked copy of the weights (1,743 MiB) and the mapped
  file pages are counted too.
- **Caveat.** At this point accuracy could not tell the formats apart, because 9 or 10 of 15 sessions overflowed
  before quantization mattered.

#### S4. Threads and core pinning. Kept: 3 threads, not pinned (benchmarks 2026-12-16 day, Pi run that night)

- **Why.** Every earlier run used 4 threads on 4 cores, never compared with anything else.
- **Change tested.** 1, 2, 3 and 4 threads, and 3 threads pinned to cores 1–3 with `taskset`.

![Thread count: speed and energy per token](results/plots/readme_threads.png)

| Threads | Decode tok/s, empty | Decode tok/s at 4,096 | Prefill tok/s, empty | Prefill tok/s at 4,096 | Decode W | J per decoded token |
|---|---|---|---|---|---|---|
| 1 | 7.02 | 1.51 | 21.69 | 9.16 | 5.16 | 0.754 |
| 2 | 7.06 | 2.23 | 42.84 | 18.19 | 5.87 | 0.846 |
| 3 | 6.82 | 2.47 | 58.66 | 24.56 | 6.25 | 0.935 |
| 4 | 6.32 | 2.49 | 43.41 | 25.15 | 6.43 | 1.019 |
| 3, pinned | 6.73 | 2.48 | 58.28 | 24.44 | 6.20 | 0.931 |

- **A flawed rule, reported as such.** The rule written before the data said: keep the setting with the lowest
  energy per token if its empty-context decode is within 5% of the fastest. That picks 1 thread. But sessions decode
  at 3,000 to 7,000 tokens of context, where 1 thread reaches only 61% of the best speed. We applied the same rule
  at 4,096 tokens instead, which picks 3 threads, and state the change of rule openly.
- **Result (Pi-5, 3 threads vs 4).** Same steps, calls and scores. Wall 1,333 → 1,313 s (−1%), energy 8.3 → 8.0 kJ
  (−4%), mean power 6.27 → 6.11 W, maximum temperature 76.0 → 72.7 °C.
- **Explanation.** Three cores already saturate the memory bus at decode, so a fourth adds power and no speed. With 4
  threads on 4 cores one thread always shares its core with the OS, the power logger and the client, and llama.cpp
  waits for the slowest thread after every operation. That is a likely cause, not a measured one. Pinning changed
  nothing measurable.

#### S4b. Flash attention off. Kept (2026-12-16)

- **Why.** llama.cpp turns flash attention on by default on this CPU, and every run so far had used it. The Night 0
  benchmark showed decode 2.4× slower at 8k tokens and 2.8× slower at 15k with it on.

![Flash attention and cache formats at depth](results/plots/readme_flash_attention.png)

| Flash attention | K / V cache | Prefill tok/s at 0 / 8k / 15k | Decode tok/s at 0 / 8k / 15k | Peak RSS GiB |
|---|---|---|---|---|
| off | 16-bit / 16-bit | 41.32 / 17.68 / 10.42 | 6.29 / 3.57 / 2.41 | 7.05 |
| on | 16-bit / 16-bit | 43.70 / 17.97 / 11.59 | 6.26 / 1.51 / 0.87 | 7.35 |
| on | 8-bit / 8-bit | 39.82 / 3.41 / 1.88 | 6.27 / 2.32 / 1.53 | 5.76 |
| on | 8-bit / 4-bit | 38.85 / 4.51 / 2.60 | 6.27 / 2.86 / 1.94 | 5.23 |

- **Change.** llama-server `-fa off`.
- **Result (Pi-5).** Wall 1,313 → 750 s (−43%), decode 780 → 385 s (−51%, 2.17 → 4.38 tok/s), prefill 529 → 363 s
  (−31%), energy 8.0 → 5.0 kJ (−37%). Same steps, calls and scores. Peak memory 5.28 → 5.58 GiB.
- **Explanation.** Decode has one query per step, and the CPU flash-attention code handles a single query with a
  kernel that walks the whole cache one dot product at a time. Without flash attention the same work is two
  ordinary matrix multiplications that use the optimized NEON kernels. The second effect solved an open problem from
  S2: flash attention's fast path needs at least 64 queries in a batch, so cached steps with few new tokens
  prefilled at about 5 to 7 tok/s instead of 23. With it off those steps run at about 25 tok/s:

| Run | New tokens in the step | Steps | Prefill s | tok/s at 3–4k depth | tok/s at ≥ 5k |
|---|---|---|---|---|---|
| S4 (flash attention on) | ≤ 64 | 19 | 159.0 | 6.1 | 3.5 |
| S4 | > 64 | 5 | 294.2 | 21.3 | 21.0 |
| S4b (off) | ≤ 64 | 19 | 31.1 | 27.6 | 21.4 |
| S4b | > 64 | 5 | 255.4 | 27.5 | 23.2 |

- **Cost.** 0.3 GiB more memory, because the attention scores of a batch are now stored as a matrix.
- **Consequence.** llama.cpp allows a quantized V cache only with flash attention. After S4b the only cache
  quantization that keeps this speed is K alone (S8).

#### Night 0: cache formats and 32k context. Not adopted (2026-12-16)

- **Why.** The custom tasks were designed for up to 32k tokens, and the baseline cache is 16k. A quantized cache
  was the candidate for making 32k fit.
- **Result.** With flash attention on, an 8-bit K+V cache prefills about 5× slower than 16-bit at depth (3.41 against
  17.97 tok/s at 8k), because the fast kernel accepts only 16-bit or 32-bit caches. At a depth of 28,672 tokens the
  16-bit cache was killed for lack of memory after 39 minutes. The 8-bit cache fit, with memory flat at 5.19 GiB,
  but had not finished filling the context when we stopped it after 233 minutes (under 2.1 tok/s).
- **Decision.** A quantized cache solves the memory problem at 32k and is far too slow there on this CPU. We kept the
  16k window and reduced what goes into it (S5a, S5b, H3) instead.

#### S8. 8-bit K cache, V stays 16-bit. Kept (2026-12-17)

- **Why.** Cache quantization is a required task, and K is the half that can be quantized without flash attention.
- **Change.** llama-server `-ctk q8_0`.
- **Rule written before the run.** Turns on Pi-7 not below S5b, custom 01 keeps its 5 correct turns, wall time at
  most 5% above S5b.
- **Result.** Pi-7: turns 22/31 → 22/31, sessions 3/7 → 3/7, wall 2,451 → 2,500 s (+2.0%), energy 16.4 → 16.4 kJ,
  peak memory 5.96 → 5.55 GiB. The sequence of calls is identical on all 7 tasks. Pi-5: wall +3%, decode 4.61 →
  4.53 tok/s.
- **Explanation.** K is half of the 1.75 GiB cache. Q8_0 stores 32 values in 34 bytes, so K shrinks from 0.875 to
  0.46 GiB; the measured saving is 0.41 GiB. Speed barely changes because at these depths the cache is a small part
  of the bytes read per token next to 1.9 GiB of weights.
- **Early-detail check, and its limit.** The specification asks that cache quantization be checked on tasks that
  need a detail from early in the session. Those turns already failed with the 16-bit cache (see S5b), so the test
  cannot show a loss of recall; it shows only that no other turn was lost.
- **Honest value.** The saved memory is not needed at 16k. It would matter for a longer context or a larger model.

#### First full test split on the Pi (S8, 2026-12-17)

With S8 all 15 test tasks ran on the Pi for the first time: 45/71 turns, 5/15 sessions, 99/99 valid calls, 1
overflow, 5,288 s (1 h 28 min), 34.2 kJ, 5.55 GiB. Every task has the same correct turns as the laptop run of S5b.

#### S9. LoRA distillation from Qwen3-8B. Rejected (2026-12-17)

- **Why.** With the same client on the dev split, Qwen3-8B (Q8_0) gets 86/122 turns and 10/26 sessions; the 1.7B
  gets 45/122 and 2/26. The 1.7B's calls are valid (≥ 99%) but often the wrong calls, so what it lacks is a better
  policy, and the 8B has one.
- **Change.** Teacher traces from the dev split only; only turns the checker scored correct. 24 sessions, 200
  targets (115 calls, 85 answers), 147,826 tokens of which 18,698 are targets, rendered exactly as the client sends
  them. LoRA rank 16, alpha 32, dropout 0.05 on all attention and MLP projections, learning rate 1e-4 with cosine
  decay, 2 epochs, 12 optimizer steps, seed 624, trained on the laptop's Arc GPU in 3,686 s (loss 0.55 → 0.21).
  Merged into the weights, converted to F16 and quantized to Q8_0, the same format as the parent.
- **Rule written before the evaluation.** Test turns above 45/71, sessions at least 5/15, validity at least 99%;
  only then a Pi run.
- **Result.** Test turns 45 → 39/71, sessions 5 → 3/15, overflows 1 → 4, validity 160/160. On dev, where it was
  trained, 45 → 59/122. Rejected by the rule; no Pi run.
- **Explanation.** The student repeats an identical read-only call step after step: 78 repeats on test against 6 for
  the parent and 0 for the teacher, until the step limit or the context runs out. The teacher often checks state
  after acting and then stops; with 200 examples the student learned to check and did not learn to stop. A loss of
  0.21 on so little data also points to memorizing the 24 sessions. This cause is a hypothesis, tested once in S9b.

#### S9b. The same LoRA with 1 epoch. Rejected (2026-12-17)

- **Why.** To test the over-training hypothesis. Written before training: one retry only, changing only the number
  of epochs, with the same rule. It is still a second look at the test split for one idea, and is reported as such.
- **Result.** Test turns 40/71, sessions 4/15, overflows 0, repeated identical calls 0. Rejected: turns must exceed
  45.
- **Explanation.** The hypothesis held: the loops are gone. The whole loss is one task. On task 130's first turn the
  student writes "I will place a buy order…" without calling `place_order`, so the next four turns use an order
  that does not exist (5/5 → 0/5). S9 calls too often; S9b stops once too early. With 24 training sessions the
  student moves between the two failure modes, not toward the teacher. More teacher data would be the next thing
  to try, and it cannot come from the test tasks.

#### S7. Q4_K_M weights, plain and with two importance matrices. Rejected (2026-12-17)

- **Why.** Each decoded token reads all 2.17 GB of Q8_0 weights; Q4_K_M reads 1.28 GB, 1.69× less. The specification
  also asks for an importance matrix built on our own traces against one built on generic text.
- **Change.** Three files from the same F16 file. Importance matrices from `llama-imatrix` over 336k tokens each:
  "own" from the prompt chains of the 26 dev tasks (no test task), "generic" from wikitext-2.
- **Rule written before the results.** Choose among the three by test turns; keep the chosen one if it is at most 2
  turns and 1 session below the parent and faster on the Pi.
- **Result on the test split.**

| File | Turns | Sessions | Valid calls | Overflows | Repeated identical calls |
|---|---|---|---|---|---|
| Q8_0 (parent) | 45/71 | 5/15 | 96/96 | 1 | 6 |
| Q4_K_M plain | 37/71 | 3/15 | 277/279 | 3 | 48 |
| Q4_K_M, imatrix on own traces | 39/71 | 5/15 | 225/226 | 3 | 17 |
| Q4_K_M, imatrix on wikitext-2 | 39/71 | 3/15 | 206/206 | 3 | 33 |

  The own-trace matrix is the best of the three and still 6 turns below Q8_0. Rejected by the rule.
- **Result on the Pi (plain file).** Pi-5: turns 9/17 → 1/17, steps 44 → 251, wall 1,412 → 3,276 s (+132%), energy
  9.5 → 21.3 kJ, peak memory 5.55 → 4.12 GiB. Pi-7: turns 22/31 → 10/31, wall 2,500 → 4,797 s. The Pi and the laptop
  give the same per-turn results, so the loss comes from the weights, not from ARM kernels.

![Decode speed by context depth: Q4_K_M and speculative decoding](results/plots/readme_decode_by_depth.png)

| Prompt tokens | 2–4k | 4–6k | 6–8k | 8–10k | 10–12k | ≥ 12k |
|---|---|---|---|---|---|---|
| Decode tok/s, Q8_0 → Q4_K_M | 4.86 → 6.71 | 4.27 → 5.81 | 3.81 → 4.84 | 3.55 → 4.48 | 3.23 → 3.97 | 2.78 → 3.46 |
| Prefill tok/s, Q8_0 → Q4_K_M | 34.2 → 28.1 | 25.7 → 22.4 | 18.8 → 17.9 | 16.4 → 15.8 | 14.6 → 13.3 | 12.3 → 11.3 |

- **Explanation.** At 4 bits the model loses the decision to stop: repeated identical calls rise from 6 to 48, and
  the extra steps fill the context. Calibrating on our own traces protects the weights that matter on our prompts
  better than wikitext does (17 repeats against 33), but not enough. Per token, decode is 24 to 38% faster, not
  1.69×, because 4-bit values and 6-bit scales must be unpacked before the dot product, and without the i8mm
  extension that work is not hidden behind memory reads. Prefill is limited by compute, so it gets up to 18% slower.
  Net: about 25% faster per token and 1.4 GiB smaller, but 3.7× as many steps, so every task metric gets worse.

#### S11. N-gram speculative decoding. Kept (2026-12-17)

- **Why.** After S10 most decoded tokens are tool calls, whose JSON structure, tool names, symbols and ids already
  appear earlier in the context. Decode runs at 3 to 5 tok/s, while a small batch prefills at about 25 tok/s, so
  checking several guessed tokens in one batch is cheaper than decoding them one by one.
- **Change.** llama-server `--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8`:
  match the last 3 tokens earlier in the context and propose up to 8 that followed. Usual values, not tuned.
- **Result.** Laptop: same scores on all 15 tasks; 169 of 172 outputs byte-identical, the other 3 with the same
  calls. Pi-7: wall 1,915 → 1,710 s (−11%), decode 638 → 461 s, energy 12.8 → 11.7 kJ, same turns. 1,001 of 3,223
  drafted tokens were accepted (31%). Pi-5: wall 1,380 → 1,217 s, decode 4.59 → 5.61 tok/s.
- **Honest reading.** Part of the gain is task 113 not entering a loop it entered under S10, a route change caused
  by numerics. On the 6 tasks with the same route the gain is −5% wall and −18% decode time.
- **Explanation.** Checking k drafted tokens reads the weights once for k+1 positions, so every accepted token saves
  almost a full read. The gain grows with depth, from +13% at 2–4k tokens to +88% at 8–10k (chart above), because
  deep steps are the slowest and copy the most from the context.

#### Full test split with the S11 stack (2026-12-17)

45/71 turns, 5/15 sessions, 95/95 valid calls, 1 overflow. Against S8: wall 5,288 → 3,025 s (−43%), energy 34.2 →
20.5 kJ (−40%), decode 3,161 → 1,060 s. Time to first call: cold 90.3 s, warm first task 83.2 s, later tasks 6 to
8 s. Prefill of new tool-output tokens was now 64% of the wall time, which motivated the harness category.

### Harness steps

These steps change only what the client shows the model or how it handles the model's output. They never touch the
tools, the answer key or the scoring, and none is keyed on a tool name or a task.

#### S2a. Append-only prompts. Kept for correctness, not speed (2026-12-06)

- **Why.** With caching on, the cached prefix failed to match on 24 of 24 later steps in S3, and 28% of the processed
  tokens were avoidable. Cause: with thinking disabled, the prompt ends in an empty `<think></think>` block and the
  model writes after it. When the client re-sends the history, the Qwen3 chat template renders earlier assistant
  turns without that block, so the new prompt no longer starts with the cached tokens.
- **Change.** `--append-prompt`: the next prompt is the previous prompt, plus the previous output, plus the tail the
  template adds after it. If the output cannot be located the client falls back to a full render and logs it
  (0 fallbacks).

| Run (Pi) | Later steps | Prefix reused / diverged | Tokens processed | Avoidable re-prefill |
|---|---|---|---|---|
| S2 (F16 + cache) | 19 | 0 / 19 | 3,589 | 1,215 (34%) |
| S3 (Q8_0 + cache) | 24 | 0 / 24 | 5,674 | 1,583 (28%) |
| S2a (Q8_0 + cache + append) | 20 | 20 / 0 | 6,812 | 386 (6%) |

- **Result (Pi-5).** Prefix reuse 0/24 → 20/20. But wall time rose 1,236 → 1,333 s (+8%) and energy 7.8 → 8.3 kJ.
  Scores are unchanged on the Pi and the laptop (27/71).
- **Why it got slower.** Two effects hid the gain. First, earlier assistant turns now keep 4 extra tokens each, and
  at temperature 0 that changed the route on two tasks: task 113 now calls `get_watchlist` and spends 498 s on one
  step (+519 s), and task 120 overflows early (−428 s). Second, the fix makes most prefills small, and small batches
  were then on the slow path that S4b removed: 79% of cached steps were in the slow regime against 37% before.
- **Verdict.** Kept because the client was sending a prompt that differed from what the model had actually seen,
  which defeated the cache on every step. It is not presented as a speed-up; the time benefit appears only after
  S4b.
- **Order note.** S2a was found after S3, so it was measured on top of S3. A reference run on F16 shows the same
  task-113 change, so the prompt causes it, not Q8_0.

#### S5a. Number lists summarized. Kept (2026-12-16)

- **Why.** S0 to S4b all score 27/71 because the same turns overflow. The oracle sizes show that most of those turns
  cannot fit even if the model makes no mistake. The cause is `get_stock_info`, which returns two arrays of 2,000
  moving-average values.
- **Change.** `--compact-outputs`: any list of more than 8 numbers is replaced by its count, first and last 3
  values, minimum, maximum and mean. Everything else is unchanged, and the raw output is still logged. It is applied
  after the tool runs and before the output is appended, so the cached prefix stays valid.

| Tool outputs shown to the model | Turns over 16k (BFCL / custom) | Largest prompt (BFCL / custom) |
|---|---|---|
| Raw | 23 (16 / 7) | 42,979 / 22,755 |
| S5a: number lists summarized | 7 (0 / 7) | 11,571 / 22,755 |
| S5b: plus lists capped at 32 | 0 | 5,502 / 7,437 |

- **Result.** Test: turns 27 → 35/71, sessions 1 → 4/15, overflows 10 → 5. Tasks 101, 135, 141 and 142 gain turns.
  Pi-5: sessions 1/5 → 2/5, turns 7 → 9/17, overflows 3 → 1; wall 750 → 1,487 s and energy 5.0 → 10.2 kJ.
- **Why the cost doubled.** It is not a slowdown. Sessions that used to stop at their first overflow now run all
  their turns: 40 steps instead of 25 and twice the prompt tokens. Decode speed per token is unchanged (4.38 → 4.39).
- **Explanation.** The values an agent needs (price, volume) are single fields and stay. The 4,000 moving-average
  values are never used by the answer key. The custom tasks do not change, because their size comes from long lists
  of ticker names, which S5a leaves alone.
- **Order check.** With a persistent server a task's first request reuses the previous task's cached system prompt,
  which made wording (not scores) depend on task order. `--cold-task-start` removes that. Warm CPU, cold CPU and
  cold GPU runs give identical per-turn scores on 15 of 15 tasks, so laptop accuracy from S5b on uses the GPU.

#### S5b. Long lists capped at 32 items. Kept (2026-12-16/17)

- **Why (dev split only).** After S5a every remaining overflow on dev came from long lists of names
  (`get_watchlist`, `get_available_stocks`, about 1,000 padded symbols each).
- **Change.** `--compact-lists 32`: a list of more than 32 items keeps its first 29, a marker saying how many were
  omitted, and its last 3.
- **How 32 was chosen.** On the dev split, before any test run, a checker tested whether a cap hides a value the
  answer key later uses. Caps of 8 to 64 hide none; caps of 3 and 4 do, which shows the checker works. Every needed
  item is in the first 5 entries, because BFCL's long-context mode puts real entries first and padding after.
- **Result.** Test: turns 35 → 45/71, sessions 4 → 5/15, overflows 5 → 1. All four custom tasks now run to the end
  (custom 03: 3/8 → 8/8). Pi-7: turns 16 → 22/31, wall 3,535 → 2,451 s, energy 24.1 → 16.4 kJ. Pi-5: wall −7%.
- **A real side effect.** Task 141 loses two turns (4/5 → 2/5): after the capped watchlist the model's reply changes
  and the route diverges. Hiding list items the user asked to see has a cost, and the cap is safe here partly
  because of where BFCL puts the real entries.
- **Early-detail turns: reached, and failed.** Custom 01 and 02 used to overflow before their last turn, the one
  that needs the early detail. Now they reach it and get it wrong. Custom 01 must send the id of the order placed
  in turn 1 (12446) and sends 12345, an order the user asked about in turn 5. The session is only 6.7k tokens long
  and the right id is about 3,500 tokens back, so this is a recall error by the model, not lost context: it prefers
  the most recent matching number.
- **Still overflowing.** Task 120, now on `get_order_details`, which returns about 7,000 characters of prose per
  call. That motivated H3.

#### S10. Final answers capped at 48 tokens. Kept (2026-12-17)

- **Why.** On the S8 full split, final-answer steps (prose after the tool results) were 2,581 s of decode, 49% of the
  wall time, and 81% of all generated tokens. BFCL scores calls and our checks read backend state, so that prose is
  never scored.
- **Change.** `--answer-cap 48`: each step asks for 48 tokens. A tool call cut at 48 is continued in a second
  request up to the normal 512; prose stops at 48.
- **How 48 was chosen.** From the S8 run only: 5 of its 88 calls are longer than 48 tokens, and all 88 start with
  `<tool_call>`, so a call can be told from an answer by its first tokens. One value was run; nothing was tuned on
  the test split.
- **Result.** Test: identical per-turn results on all 15 tasks. Pi-7: wall 2,500 → 1,915 s (−23%), energy 16.4 →
  12.8 kJ (−22%), generated tokens 5,241 → 2,922, decode 1,219 → 638 s. 17 of 27 answers hit the cap; 1 call needed
  a continuation. Pi-5 alone: only −2%.
- **Why Pi-5 gains so little.** Task 113 changes route after a capped answer and repeats `get_stock_info` to the
  step limit (6 → 23 steps), which costs about what the shorter answers save there.
- **Risk.** A later turn might need a detail the model wrote only in a cut answer. No scored turn changed on the 15
  test tasks, which is evidence for these tasks only.

#### H1 + H2. Repeated-text dedup with a repeated-call stub. Rejected on the dev split (2026-12-17)

- **Why.** Task 120 loops on one call, and 7 of 20 order-detail outputs repeat text the model has already seen.
- **Change.** `--dedup-text`: a string longer than 200 characters already shown in the task becomes a one-line
  reference. `--dedup-calls`: an identical call with an identical result is shown as "same result as step N,
  nothing has changed since".
- **Result (dev, laptop).** Overflows 4 → 0 and wall time 2,014 → 1,718 s (−15%), but turns 43 → 41/122. The rule
  allowed a loss of 1.
- **Explanation.** All of the loss is task 126. Its first turn loops on read-only calls up to the step limit; nothing
  changes state, so BFCL scores the turn correct. The stub ends the loop, and the model then makes state-changing
  calls nobody asked for (`fund_account`, `withdraw_funds`). Lesson: a shorter result does not stop a loop, and on
  this benchmark breaking a harmless loop can be worse than letting it run.

#### H3. Long prose capped at 160 characters. Kept (2026-12-17)

- **Why.** `get_order_details` returns 8 filler paragraphs, about 1,594 tokens per call, and is the only tool with
  long prose. In the S11 full split, 1,492 of 1,931 s of prefill came right after such outputs, and task 120 alone
  took 811 s. No task question asks about that prose.
- **Change.** `--cap-strings 160`: any string longer than 160 characters is cut at the last word boundary and
  followed by a note of how many characters were omitted. The value was fixed before any run so that the first
  sentence of each paragraph survives.
- **Result.** Dev: turns 43 → 44/122, overflows 4 → 1. Test: 45/71, the same turns on every task, overflows 1 → 0.
  Pi-7: wall 1,710 → 928 s (−46%), prefill 1,227 → 397 s (−68%), energy 11.7 → 6.2 kJ, prompt tokens processed
  25,009 → 11,375, peak memory 5.56 → 5.04 GiB.
- **Explanation.** Each order-details output falls from about 1,600 to about 300 tokens. Prefill at these depths is
  about 20 tok/s, so each call saves about a minute, and every later step attends over a shorter context. Task 120
  no longer overflows; it still loops and still scores 0/3.

#### H1 on top of H3. Repeated-text dedup alone. Kept, marginal (2026-12-17)

- **Result.** Dev 44 → 44; test identical on every task; Pi-7 wall 928 → 919 s (−1%), energy 6.2 → 6.1 kJ.
- **Honest reading.** H3 had already removed most of the repeated text. The gain is within run-to-run noise. It is
  kept because the rule was met and no score changed, and it should not be presented as a measurable speed-up.

#### H6. System-prompt KV snapshot. Kept (2026-12-19)

- **Why.** The first call of a session waits for the prefill of the system prompt: 30 tool schemas, 3,006 tokens,
  about 77 s on the Pi. The prompt is identical for every task.
- **Change.** `--slot-snapshot`: the client prefills the prompt once, saves the server slot to a file (264 MB) and
  restores it at the start of every task. The file name hashes the prompt, model, build and server flags, so a
  changed setup never restores a stale cache.

| Run (Pi) | Cold first call | Warm first call, first task | First request: new / cached tokens |
|---|---|---|---|
| S11 + H3 + H1, warm server | 90.3 s | 83.8 s | 3,062 / 0 |
| H6, warm server | 90.1 s (snapshot built in this run) | 7.1 s | 56 / 3,006 |
| Control, every task started cold | 91.9 s | 85.4 s | 3,040 / 0 |
| H6, every task started cold | 15.9 s | 9.2 s | 34 / 3,006 |

- **Result.** Laptop: same per-turn result on 15 of 15 tasks. Paired Pi check on 4 tasks outside Pi-7, both runs
  starting every task cold: wall 827 → 529 s (−36%), prefill 484 → 178 s, energy 5.6 → 3.5 kJ, same turns.
- **Why Pi-7 got slower.** Wall time rose 919 → 1,258 s, all of it on task 120 (35 → 60 steps, 0 turns either way).
  With H6 every task starts from the same state, and the Pi now takes exactly the laptop's route on task 120, which
  includes a costly `get_transaction_history` step. H6 removed a dependence on task order; it did not make any step
  slower.
- **Caveat.** The cold numbers had the model and the snapshot in the page cache. Read from storage, a cold start is
  about 25 s.

#### H10. The answer cap also continues a call that follows prose. Kept as a fix (2026-12-20)

- **Why.** S10 continues a capped output only if it starts with `<tool_call>`. When the model writes "I apologize…
  let me try again." and then a call, the call is cut at 48 tokens, fails validation and is retried until the step
  limit. Dev split: 38 such steps, all in one task. Test split: 0. It was found in a demo rehearsal, and the
  decision used only dev, test and Pi results.
- **Change.** `--cap-continue-anywhere`: continue if `<tool_call>` appears anywhere in the capped output.
- **Result.** Dev: unclosed calls 38 → 0, validity 86.5% → 95.0%, turns unchanged at 44/122. Test and Pi: identical.
- **Reading.** The fix completes the call; it cannot make a wrong call right, so no turn is gained. It is one clear
  case of validity and success moving separately.

### Final system

**Kept chain.** S0 → S1 → S2 → S3 → S2a → S4 → S4b → S5a → S5b → S8 → S10 → S11 → H3 → H1 → H6 → H10.

![Full test split on the Pi: four stacks](results/plots/readme_full_split.png)

| Full-split run on the Pi (15 tasks) | Sessions | Turns | Valid calls | Overflows | Steps | Wall s | Prefill s | Decode s | Energy kJ | Peak RSS GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| S8 | 5/15 | 45/71 | 99/99 | 1 | 156 | 5,288 | 2,104 | 3,161 | 34.2 | 5.55 |
| S11 | 5/15 | 45/71 | 95/95 | 1 | 154 | 3,025 | 1,931 | 1,060 | 20.5 | 5.56 |
| S11 + H3 + H1 | 5/15 | 45/71 | 113/113 | 0 | 174 | 1,823 | 689 | 1,084 | 12.0 | 5.02 |
| Final: + H6 + H10 | 5/15 | 45/71 | 144/144 | 0 | 201 | 2,225 | 988 | 1,166 | 14.7 | 5.41 |

**Why the final run is slower than the one before it.** Wall time rose 1,823 → 2,225 s with the same scores. All of
it is two tasks that changed route without changing score: task 120 (35 → 60 steps, 230 → 670 s) and task 123
(8 → 10 steps). Without them, wall time fell 1,514 → 1,456 s. At temperature 0 a tiny numerical difference at the
start of a task can flip one token and send the agent down another path, so route-level wall time on 2 of 15 tasks
is noise of about ±400 s on this split. That is why a headline number must name its run: on the baseline's 5 tasks
the final stack takes 953 s (69× less than the baseline), and the previous run took 591 s (112×). We report the
slower, final one.

**Per task, final run on the Pi.**

| Task | Baseline turns | Final turns | Final session | Steps | Largest context | Wall s | Energy J |
|---|---|---|---|---|---|---|---|
| 101 | 1/3 | 3/3 | pass | 6 | 3,700 | 59 | 386 |
| 111 | 1/4 | 1/4 | fail | 8 | 3,686 | 72 | 456 |
| 113 | 0/2 | 0/2 | fail | 6 | 3,776 | 58 | 384 |
| 120 | 0/3 | 0/3 | fail | 60 | 12,564 | 670 | 4,535 |
| 121 | 1/4 | 1/4 | fail | 8 | 4,113 | 93 | 605 |
| 123 | 0/4 | 0/4 | fail | 10 | 4,382 | 100 | 652 |
| 130 | 5/5 | 5/5 | pass | 10 | 4,172 | 95 | 622 |
| 135 | 2/4 | 4/4 | pass | 8 | 4,536 | 114 | 762 |
| 141 | 2/5 | 2/5 | fail | 10 | 4,587 | 130 | 855 |
| 142 | 3/5 | 5/5 | pass | 10 | 4,072 | 102 | 662 |
| 146 | 0/4 | 0/4 | fail | 7 | 3,869 | 82 | 524 |
| custom 01 | 0/6 | 5/6 | fail | 14 | 4,752 | 153 | 995 |
| custom 02 | 4/6 | 5/6 | fail | 12 | 4,514 | 129 | 837 |
| custom 03 | 3/8 | 8/8 | pass | 16 | 5,185 | 175 | 1,147 |
| custom 04 | 5/8 | 6/8 | fail | 16 | 5,237 | 193 | 1,261 |
| Total | 27/71 | 45/71 | 5/15 | 201 | | 2,225 | 14,682 |

Seven tasks gain turns, eight are unchanged and none loses any. The 10 sessions that still fail do so with no
invalid call and no overflow: what remains is the model choosing the wrong action, repeating a read, or recalling
the wrong detail. The limit has moved from the hardware and the context window to the decisions of a 1.7B model.

**Memory.**

![Peak memory after each step](results/plots/readme_memory.png)

Memory was never the binding limit at 16k. Peak resident memory moved between 5.0 and 6.0 GiB: down with Q8_0
weights and the 8-bit K cache, up with flash attention off and with longer sessions.

**Time to first call (Pi).** Baseline 2,171 to 2,195 s cold. S2: 108 to 110 s warm on the first task. S11: 90.3 s
cold, 83.2 s warm on the first task. Final: 13.8 s cold with the model in the page cache (about 25 s from storage),
7.2 s warm.

**Early-detail tasks.** The baseline overflowed before reaching either early-detail request in the test split. The
final system reaches both and completes neither. In custom 02 it withdraws 25,000 where 2,500 is correct. In custom
01 it first sent a more recent, wrong order id; since H3 it sends the right id and quantity on both machines, and
the turn fails only because the recipient is given as a name instead of a user id. One task is not enough to claim
that a shorter context improves recall.

**Live demo.** Three six-turn tasks written on 2026-12-19, after the final stack was chosen, in neither split.
The recording below is demo 1 on the Pi with the final stack (2026-12-20), shown by the live demo page at 4× speed:
one frame for every 2 s of the 99.5 s run, with the last frame held.

![Recorded demo run on the Pi, replayed in the live demo page](docs/demo/demo_01_pi.gif)

What the recording shows, turn by turn:

| Turn | Request | Call the agent made | Result |
|---|---|---|---|
| 1 | What's on my watchlist? | `get_watchlist()` | correct |
| 2 | Take OMEG off my watchlist. | `remove_stock_from_watchlist(symbol='OMEG')` | correct |
| 3 | Show me all the Technology sector stocks. | `get_available_stocks(sector='Technology')`; 7,051 characters of output, 306 shown to the model | correct |
| 4 | Place a buy order for 15 shares of Tesla at $667.92. | `place_order(order_type='Buy', symbol='TSLA', price=667.92, amount=15)`: the right order, placed without the `get_symbol_by_name` lookup the answer key makes first | wrong |
| 5 | Actually, cancel that order. | `cancel_order(order_id=12446)` | correct |
| 6 | Send Bob a message … and include the order ID. | `send_message(receiver_id="bob", …12446…)`: the right order id from two turns earlier, but a name where a user id is required | wrong |

The page shows, live: prefill and decode speed, power, energy, temperature, memory, how full the KV cache is, the
latency of each turn split into prefill, decode, tool and client time, every call with its validity, how much of each
tool output the model was shown, and the exact prompt text sent, with the cached part marked. The end frame is also
saved as a still: [docs/demo/demo_01_pi_end.png](docs/demo/demo_01_pi_end.png).

There is no screen-capture video in the repository. The GIF is drawn from the event log that the demo page saved
while the run happened ([dashboard/recordings/](dashboard/recordings/)), by
[analysis/demo_gif.py](analysis/demo_gif.py); every number in it is from that run. To watch any recorded run at
full length, start `dashboard\start_live.cmd`, choose "Replay a recording" and pick a file. Demo notes:
[docs/demo.md](docs/demo.md).

All three demo tasks, recorded on the Pi:

| Task | Turns | Steps | Valid calls | Wall s | Prefill s | Decode s | First call s | Energy J |
|---|---|---|---|---|---|---|---|---|
| Demo 1 | 4/6 | 12 | 6/6 | 99.5 | 23.6 | 74.4 | 11.6 | 647 |
| Demo 2 | 4/6 | 11 | 7/7 | 123.2 | 36.7 | 85.4 | 18.9 | 800 |
| Demo 3 | 3/6 | 30 | 25/25 | 202.5 | 47.6 | 149.8 | 10.2 | 1,315 |

11 of 18 turns right, no session completed, 38 of 38 calls valid, peak memory at most 4.99 GiB, not throttled. The
failures match those on the test split: a name where a user id is required, a skipped lookup, a repeated read.

### Not done, and open points

| Item | Status |
|---|---|
| Baseline on the Pi for all 15 test tasks | Not feasible: 5 tasks took 18.3 h, the other 10 would take about 94 h. Their accuracy is from the laptop |
| A 32k context | Tested on Night 0 and abandoned: 16-bit runs out of memory, 8-bit is too slow |
| Grammar or JSON-schema constrained decoding (optional) | Not run. Validity was already 99% or more, so it was not the bottleneck |
| Size selection: 4B or 8B at low precision under the same memory (optional) | Not run |
| AWQ scales folded into the weights before Q4_K_M | Planned on 2026-12-20 ([docs/awq_plan.md](docs/awq_plan.md)), not run. It would test whether 4-bit can keep the stop decision |
| Mixed precision or KIVI-style cache quantization beyond stock formats | Not run. Only formats that llama.cpp provides were tested |
| Harness candidates H4, H5, H7, H8, H9 (act-on-promise, facts ledger, schema compaction, actionable errors, context-budget sweep) | Listed with motivation in [results/harness_improvements.md](results/harness_improvements.md), not run |
| Memory-bandwidth ceiling | Inconclusive: STREAM reads below what decode achieves |
| F16 against BF16 at the logit level | Not checked beyond identical outputs and scores |
| Peak memory of Q8_0 without the mapped file | Not re-measured with `--no-mmap` |
| Exact commands for the F16 and Q8_0 files | Reconstructed from GGUF metadata; the original shell history was not kept |
| Test-split use | Some keep or reject decisions used test results, so the reported accuracy may be optimistic for unseen tasks |

### Lessons

1. Fit the number format to the CPU first. BF16 to F16 alone took 18 h 20 min to 1 h 6 min with no change in output.
2. A default can be the largest cost. Flash attention, on by default, halved decode speed at depth on this CPU.
3. Accuracy came from managing the context, not from the weights. Two client-side rules took sessions from 1 to 5
   of 15; every attempt to change the weights lowered accuracy.
4. Smaller is not faster when behaviour changes. Q4_K_M is 25% faster per token and 2.3× slower per task.
5. At temperature 0 a one-token difference can change an agent's route. Compare speed on tasks with the same route,
   and name the run behind every headline number.
6. Write the rule before the run, and say so when the rule was wrong.

## Repository layout

| Path | Contents |
|---|---|
| [harness/](harness/README.md) | Client: prompts, tool execution, validity checks, scoring, logging, output shortening, demo |
| `tasks/` | Frozen dev/test split, 30 tool schemas, 8 custom long tasks, 3 demo tasks, success checks |
| [pi/](pi/README.md) | Setup check, power logger, benchmark and run scripts for the Pi |
| `quant/` | Calibration text and logs for the Q4_K_M experiments |
| `distill/` | LoRA distillation from Qwen3-8B: dataset, training, conversion to GGUF |
| `analysis/` | Scripts that produce the lineage tables, failure analysis and Pareto plots |
| `report/` | LaTeX source of the report and the script that generates its tables and figures |
| `results/` | Run logs, benchmarks, plots, acceptance rules, lineage |
| [dashboard/](dashboard/README.md) | Progress dashboard and live demo page |
| `docs/` | Project specification, presentations, demo notes; `docs/archive/` holds outdated working documents |
| `llama.cpp/` | Runtime, as a pinned submodule |

Not in the repository because of size: `models/`, `hf/` (checkpoints) and `external/` (BFCL).

## Versions and settings

| Component | Version |
|---|---|
| Board | Raspberry Pi 5, 8 GB, 4 × Cortex-A76 at 2.4 GHz, active cooling |
| OS | Debian 13.7, kernel 6.18.60, 16 KiB pages, `performance` governor |
| Compiler | GCC 14.2 |
| llama.cpp | `dde879bc4f954b809892fd0d660515f42536394a` (b12032) |
| BFCL (gorilla) | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` |
| Qwen3-1.7B | Hugging Face revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Client and Pi scripts | Python 3 standard library and Bash |
| Plots and report figures | Matplotlib |
| Distillation | PyTorch 2.14.1 (XPU), Transformers 4.57.6, PEFT (version not recorded) |

The client and Pi scripts need only Python 3 (the laptop runs used 3.14) and no packages. Plots need Matplotlib.

All runs use a 16,384-token context, temperature 0, seed 624, thinking disabled, and at most 20 model requests per turn.

## Setup

Run everything from the repository root. On the Pi, clone into the home directory, because `pi/run_one.sh` expects
`~/ai624-grp1-a1`.

### 1. Code and benchmark

```bash
cd ~
git clone --recurse-submodules https://github.com/Mufaddal2153/ai624-grp1-a1
cd ai624-grp1-a1
git clone https://github.com/ShishirPatil/gorilla external/gorilla
git -C external/gorilla checkout 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
python3 -m harness.selftest
```

The self-test needs no model. It replays the reference solution of all 41 tasks and must end with `ALL OK`.

### 2. Build llama.cpp

```bash
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build llama.cpp/build -j4
```

On the Pi, OpenMP is on, KleidiAI is off, and the native build resolves to
`-mcpu=cortex-a76+crc+crypto+dotprod+noi8mm+nosve+nosme`.

### 3. Models

Do the conversion on a laptop or desktop in a Python virtual environment, then copy the GGUF files to `models/` on the Pi.

```bash
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir hf/Qwen3-1.7B
mkdir -p models
python llama.cpp/convert_hf_to_gguf.py hf/Qwen3-1.7B --outtype bf16 --outfile models/Qwen3-1.7B-BF16.gguf
python llama.cpp/convert_hf_to_gguf.py hf/Qwen3-1.7B --outtype f16 --outfile models/Qwen3-1.7B-F16.gguf
llama.cpp/build/bin/llama-quantize models/Qwen3-1.7B-F16.gguf models/Qwen3-1.7B-Q8_0.gguf Q8_0
```

Expected sizes: 4,069,679,488 bytes for BF16 and F16, and 2,165,039,488 bytes for Q8_0. The original F16 and Q8_0
command lines were not recorded, so those two are reconstructed from the metadata in the files.

### 4. Prepare the Pi

```bash
python3 pi/check_setup.py --fix-governor --models-dir models --llama-dir llama.cpp
```

This checks the board, build, power supply and temperature, and sets the `performance` governor, which needs sudo.
`vcgencmd get_throttled` must read `0x0` before any measurement.

## Run the agent

```bash
python3 -m harness.demo --task demo_01 --power    # a prepared task outside the dev and test splits
python3 -m harness.demo --free --power            # type your own requests; an empty line ends the session
```

The defaults are the final configuration. The first run saves a snapshot of the system prompt, which takes about 90 s;
later runs restore it. Drop `--power` when not on a Pi. For the browser version, see [dashboard/](dashboard/README.md).

## Reproduce the reported results

The commands below cover every table and figure of the report. The run folders named here are in `results/runs/`, and
the `run_*.json` file in each holds the exact client arguments and server command that produced it.

**Baseline on the Pi** (five tasks, about 18 hours). For the full split, use `--split test`, which we estimate would
take more than four days.

```bash
python3 -m harness.run --tag baseline-bf16 --power \
  --split multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_113,multi_turn_long_context_120,multi_turn_long_context_130 \
  --server-bin llama.cpp/build/bin/llama-server --model models/Qwen3-1.7B-BF16.gguf \
  --ctx 16384 --server-args "--cache-ram 0"
```

**Final system on the Pi** (full test split, about 40 minutes). Use a new run name: an existing one is resumed, and its
finished tasks are skipped.

```bash
bash pi/run_one.sh my-final-run models/Qwen3-1.7B-Q8_0.gguf \
  "--cache-ram 0 -fa off -ctk q8_0 --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8" \
  test --compact-outputs --compact-lists 32 --answer-cap 48 --cap-strings 160 \
  --dedup-text --slot-snapshot --cap-continue-anywhere
```

`pi/run_one.sh` also sets 3 threads, prompt caching, append-only prompts and power logging, and waits for the board to
cool to 50 °C.

**Throughput benchmark on the Pi**

```bash
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag q8_0 --depths 0,2048,4096 -p 128 -n 32
```

**Tables and plots from the logs in this repository** (no Pi or model needed). These overwrite `results/lineage.md` and
`results/plots/`.

```bash
python3 analysis/lineage.py
python3 analysis/pareto.py
```

**The report.** The script regenerates the result tables and data figures from the logs. The build needs XeLaTeX and the
Times New Roman font.

```bash
python3 report/make_assets.py
cd report
xelatex main && bibtex main && xelatex main && xelatex main
```

### Every step on the Pi

Table 6 of the report has one row per step. Each row is one run of the same command with different settings:

```bash
python3 -m harness.run --tag <name> --power --split <tasks> \
  --server-bin llama.cpp/build/bin/llama-server --model models/<model> \
  --ctx 16384 --threads <n> --server-args "<server args>" <client flags>
```

Each row below adds its settings to the row above it. S7 is the exception: it only swaps the model of S8.

| Step | Recorded run | Model | Threads | Server args | Client flags |
|---|---|---|---|---|---|
| S0 | `baseline-bf16_20261123_212743` | `Qwen3-1.7B-BF16.gguf` | 4 | `--cache-ram 0` | none |
| S1 | `f16_p2` | `Qwen3-1.7B-F16.gguf` | 4 | same | none |
| S2 | `f16-cache_p2` | same | 4 | same | `--cache-prompt` |
| S3 | `q8-cache_p2` | `Qwen3-1.7B-Q8_0.gguf` | 4 | same | same |
| S2a | `q8-cache-append_p2` | same | 4 | same | add `--append-prompt` |
| S4 | `s4-t3_n1` | same | 3 | same | same |
| S4b | `s4b-fa0_n1` | same | 3 | add `-fa off` | same |
| S5a | `s5a_n1` | same | 3 | same | add `--compact-outputs` |
| S5b | `s5b32_n1` | same | 3 | same | add `--compact-lists 32` |
| S8 | `s8-ctkq8_n2` | same | 3 | add `-ctk q8_0` | same |
| S7 (rejected) | `s7-q4km-plain_n2` | `Qwen3-1.7B-Q4_K_M-plain.gguf` | 3 | as S8 | as S8 |
| S10 | `s10-cap48_n2` | `Qwen3-1.7B-Q8_0.gguf` | 3 | as S8 | add `--answer-cap 48` |
| S11 | `s11-ngram_n2` | same | 3 | add `--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8` | same |
| H3 | `h3-cap160_n3` | same | 3 | same | add `--cap-strings 160` |
| H1 | `h13-cap160-dedup_n3` | same | 3 | same | add `--dedup-text` |
| H6 | `h6-snapshot_n4` | same | 3 | same | add `--slot-snapshot` |
| H10 | `h10-anywhere_n4` | same | 3 | same | add `--cap-continue-anywhere` |

Tasks (`--split`): S0 to S4b ran the five BFCL tasks of the baseline command above. S5a onward ran those five plus
`custom_long_context_01,custom_long_context_03`. From S4 onward, `pi/run_one.sh` is a shortcut that fixes 3 threads,
`--cache-prompt --append-prompt` and `--power`, as in the final-system command above.

**Full test split on the Pi** (Table 12). Use `pi/run_one.sh` with split `test` and the settings of S8, S11, H1 or H10.
The recorded runs are `s8-full-test_n2`, `final-s11-full-test_n2`, `final-h13-full-test_n3` and
`final-h10-full-test_n4`.

**Paired snapshot test** (H6). Two runs on `multi_turn_long_context_135,multi_turn_long_context_142,custom_long_context_02,custom_long_context_04`,
both with the H1 settings and `--cold-task-start`; one adds `--slot-snapshot`. Recorded as `h6b-control_n4` and
`h6b-snapshot_n4`.

### Accuracy runs on the laptop

Turn and session scores for each step come from the same client on a laptop, with the same GGUF files. We used the
official llama.cpp b12032 Windows release builds, unpacked to `external/llama-win/` (CPU) and
`external/llama-win-vulkan/` (Vulkan). Any build of commit `dde879bc4` should work with `--server-bin` pointed at it,
but scores can differ slightly between kernels.

```bash
# S0 to S5a: CPU build, 4 threads, the model and client flags of the step
python -m harness.run --split test --tag <name> --server-bin external/llama-win/llama-server.exe \
  --model models/<model> --ctx 16384 --threads 4 --server-args "--cache-ram 0" <client flags>

# S5b onward: Vulkan build, each task started on an empty cache
python -m harness.run --split test --tag <name> --server-bin external/llama-win-vulkan/llama-server.exe \
  --model models/<model> --ctx 16384 --threads 4 --server-args "--cache-ram 0 -ngl 99 <speculation args from S11>" \
  --cache-prompt --append-prompt --cold-task-start <client flags>
```

`-fa off`, `-ctk q8_0` and `--slot-snapshot` were not used on the laptop, except `--slot-snapshot` in the H6 run.
For the development split, use `--split dev`. `harness/run_h_host.sh <name> <split> <port> [flags]` wraps the second
command for the S11 settings, and `python -m harness.shard` runs one split as parallel shards.

### Failure analysis (Table 5)

```bash
python -m harness.run --split test --tag baseline-bf16-host --server-bin external/llama-win/llama-server.exe \
  --model models/Qwen3-1.7B-BF16.gguf --ctx 16384 --threads 4 --server-args "--cache-ram 0"
python -m harness.oracle --split test --tag oracle16k-bf16-host --server-bin external/llama-win/llama-server.exe \
  --model models/Qwen3-1.7B-BF16.gguf --ctx 16384 --threads 4
python analysis/gap.py --free results/runs/baseline-bf16-host_<time> --oracle results/runs/oracle16k-bf16-host_<time>
```

The second command repeats every turn from the reference history. To rerun only the analysis on our logs, use
`baseline-bf16-host_20261122_012100` and `oracle16k-bf16-host_20261124_210455`. The check that list truncation hides
no value a reference solution needs is `python -m analysis.cap_check --split dev --caps 16,32,64` (no model needed).

### Benchmarks on the Pi

`pi/night0.sh` runs the thread sweep, the core-pinning check, the flash-attention and cache-format runs of Figure 4,
and STREAM, in about nine hours. It expects `stream.c` in `~/stream/`. The individual commands are:

```bash
# baseline throughput at three depths (BF16; repeat with the F16 and Q8_0 files and -r 3)
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-BF16.gguf --tag baseline-bf16 --depths 0,2048,4096 -p 128 -n 32 -r 1
# threads: prefill and decode at depth 0 and 4,096, then decode only (t = 1, 2, 3, 4)
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag thr-t3 -t 3 --depths 0,4096 -r 2
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag thr-dec-t3 -t 3 --depths 0 -p 0 -n 256 -r 3
taskset -c 1-3 bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag thr-t3-pin123 -t 3 --depths 0,4096 -r 2
# flash attention and cache formats against depth (Figure 4)
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa0-f16 --depths 0,8192,15360 -r 1 -- -fa off
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-f16 --depths 0,8192,15360 -r 1 -- -fa on
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-q8q8 --depths 0,8192,15360 -r 1 --ctk q8_0 --ctv q8_0 -- -fa on
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-q8q4 --depths 0,8192,15360 -r 1 --ctk q8_0 --ctv q4_0 -- -fa on
bash pi/run_llama_bench.sh -m models/Qwen3-1.7B-Q8_0.gguf --tag kv-fa1-q8q8-32k --depths 28672 -r 1 --ctk q8_0 --ctv q8_0 -- -fa on
# STREAM, optimized build
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=100000000 -DNTIMES=20 ~/stream/stream.c -o ~/stream/stream_opt
OMP_NUM_THREADS=4 OMP_PROC_BIND=spread ~/stream/stream_opt
```

Results are written to `results/bench/<tag>_<time>/`. The first STREAM measurement (8.5 GB/s) used an earlier build
whose compile flags were not recorded. The memory breakdown comes from starting `llama-server` once per weight format
with `-c 16384 -lv 4` and reading the allocation lines of its log (`results/memory_breakdown_*.log`); the full command
line was not recorded.

### Rejected experiments

These ran on the laptop and need extra Python packages: PyTorch, Transformers, PEFT and PyArrow. Use the laptop
binaries from the section above, or the same tools from `llama.cpp/build/bin/`.

**Q4_K_M weights (S7).** The calibration text from our own traces comes from the development split only.

```bash
python -m quant.make_calib --own distill/data/calib-teacher-chains.jsonl distill/data/calib-student-chains.jsonl \
  --tokenizer hf/Qwen3-1.7B --out-own quant/calib-own.txt --out-generic quant/calib-generic.txt
llama-imatrix -m models/Qwen3-1.7B-F16.gguf -f quant/calib-own.txt -o quant/imatrix-base-own.gguf -c 512 --chunks 256
llama-imatrix -m models/Qwen3-1.7B-F16.gguf -f quant/calib-generic.txt -o quant/imatrix-base-generic.gguf -c 512 --chunks 256
llama-quantize models/Qwen3-1.7B-F16.gguf quant/Qwen3-1.7B-Q4_K_M-plain.gguf Q4_K_M
llama-quantize --imatrix quant/imatrix-base-own.gguf models/Qwen3-1.7B-F16.gguf quant/Qwen3-1.7B-Q4_K_M-imat-own.gguf Q4_K_M
llama-quantize --imatrix quant/imatrix-base-generic.gguf models/Qwen3-1.7B-F16.gguf quant/Qwen3-1.7B-Q4_K_M-imat-generic.gguf Q4_K_M
```

The generic text needs WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`) in the local Hugging Face cache. The
`llama-imatrix` lines are reconstructed from the settings in `results/lineage.md` and the logs in `quant/`; the
original command lines were not saved. `quant/run_s7_host.sh` then scores the three files on the test split with the
S5b settings. The Pi run of the plain file is the S7 row of the table above.

**LoRA distillation (S9, S9b).** The teacher is Qwen3-8B at Q8_0, run on the development split with the S5b laptop
settings (recorded as `teacher-8b-q8-dev-host_20261217_020201`). Its conversion command was not recorded; it follows
the 1.7B commands in Setup. The training set built from that run is in the repository, so training can start at the
second command.

```bash
# needs an idle llama-server with the student model on port 8090, used only to render the chat template
python -m distill.build_dataset --run results/runs/teacher-8b-q8-dev-host_20261217_020201 \
  --url http://127.0.0.1:8090 --out distill/data/teacher-8b-dev.jsonl
python -m distill.train_lora --base hf/Qwen3-1.7B --data distill/data/teacher-8b-dev.jsonl --out distill/runs/lora-r16 --epochs 2
python -m distill.merge_to_gguf --base hf/Qwen3-1.7B --adapter distill/runs/lora-r16/adapter \
  --out distill/runs/lora-r16 --name Qwen3-1.7B-lora-r16 --type Q8_0
```

Score `models/Qwen3-1.7B-lora-r16-Q8_0.gguf` with the laptop command for S5b. S9b is the same with `--epochs 1`;
`distill/run_s9b.sh` chains it, but contains the path of our Python environment. Training ran on an Intel Arc GPU
through PyTorch XPU and took about one hour.

### What is and is not exactly repeatable

Every reported number can be recomputed from the logs in `results/` without a Pi. New runs repeat the settings, not the
exact numbers. Timing varies between runs, and a single different token can change the path an agent takes. Expect the same scores more
reliably than the same wall time.

## Logs

Each folder in `results/runs/` holds `steps.jsonl` (one line per model request) and `sessions.jsonl` (one line per
task). Pi runs also hold power samples, the server log and an environment report. Fields are described in
[harness/README.md](harness/README.md). Power is the sum over the Pi's power-management rails, which reads below
wall power but is consistent between runs.
