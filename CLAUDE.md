# CLAUDE.md — AI624 Project A1: Long Context Tool-Calling Agent on Raspberry Pi 5

Context for Claude Code. Read this before working in this repo.
**Source of truth:** `docs/A1_spec.txt` (verbatim A1 text from `Project_Description_AI624_2026.pdf`).
If this file and the spec disagree, the spec wins — fix this file.

## Project in one paragraph
Course project (LUMS AI624, Fall 2026, 30% of course grade, team of 4–5). Build an on-device agent on a
Raspberry Pi 5 (8 GB) that completes multi-step BFCL tasks by calling tools, with every token processed on the Pi
via llama.cpp / llama-server. Each turn: model emits a structured tool call → tool runs locally → output appended
to context. Start from a deliberately unoptimized baseline and improve it through a documented **improvement
lineage**. Grading rewards the causal chain (measured deficiency → change → delta on all metrics → explanation),
and breadth + rigor over one big win. Well-explained negative results earn credit. No fixed latency thresholds:
progress is judged against our own baseline.

## Scope (from spec)
- Single agent, fixed set of **~20–30 tools** from BFCL multi-turn backends in **long-context mode**, text only.
- BFCL sessions: **10k–20k tokens**. Our custom long tasks: **16k–32k tokens**.
- Out of scope: multi-agent orchestration, models served from another machine.

## Fixed decisions
- **Model family:** Qwen3 (0.6B / 1.7B / 4B / 8B), full GQA attention in every layer. Fixed for the project.
  Hybrid/linear-attention families (e.g. Qwen3.5) are NOT allowed. Switching family is not an improvement.
- **Size selection must be justified by our own measurements** (Track A rule: ~1B is a poor choice; the
  baseline must be genuinely hard to run). Spec requirement says "BF16 2–4B configuration"; A1 text names
  Qwen3-1.7B. Justification to show with measurements: 4B BF16 ≈ 7.5 GiB weights + 2.25 GiB KV @16k does not
  fit 8 GB beside the OS → 1.7B is the largest Qwen3 member whose BF16 baseline fits.
- **Baseline:** Qwen3-1.7B, BF16 weights, 16k F16 KV cache, stateless client re-sending full history every turn,
  all tool schemas in system prompt, unconstrained sampling, default build settings. **Prompt caching disabled**
  (`cache_prompt: false` in llama-server requests).
- **Baseline vs >16k tasks:** custom tasks reach 32k but the baseline cache is 16k → baseline will overflow on
  them. Record that as a measured failure (it is the motivation for weight/KV compression), don't hide it.
- **Tool subset (team decision, 2026-11-08):** TradingBot (20) + MessageAPI (10) = 30 tools, 33 BFCL tasks. Split frozen
  in `tasks/bfcl_split.json` (v2, 2026-11-22: 22 dev / 11 test, seed 624, stratified by backend group × whether the
  answer key needs `get_stock_info`; v1 stratified by backend only and put all 5 tasks without it in test).
- **Measured: one long-context `get_stock_info` output = 31,665 Qwen3 tokens** (digits tokenize one per token), so it
  overflows 16k and even 32k context. 28 of 33 tasks need it. `get_transaction_history` = 49,314 tokens. Plus 8 custom tasks (4 dev / 4 test; test has 2 early-detail).
- 4B/8B only appear later at low precision (optional size-selection experiment under equal memory budget).

## Key numbers (spec, Qwen3-1.7B: L=28, H_kv=8, d_h=128)
- KV cache = 2·L·H_kv·d_h·b bytes/token = **112 KiB/token @16-bit** → 1.75 GiB @16k, 3.5 GiB @32k.
- BF16 weights ≈ **3.8 GiB**. At 32k, BF16 weights + 16-bit KV don't fit 8 GB with OS + pipeline.
- Prefill is compute-bound; decode is bandwidth-bound (every token reads all weights + whole KV cache), so
  decode slows as the session grows; at 32k the cache is comparable to the weights.
- Stateless client re-prefills everything each turn → total prefill grows quadratically with turn count.
- TradingBot ground-truth calls alone return ~11k tokens of tool output per task (vs 2–4k for other backends).

## Benchmark
- BFCL `multi_turn_long_context`, 20–30 functions, **TradingBot mandatory**. A second backend is our choice,
  not a spec requirement (spec only says the functions come from BFCL's multi-turn backends).
- Call accuracy = **per-turn accuracy**; session success = multi-turn tasks using only the chosen functions.
- **≥5 custom tasks** over the same backends reaching 16k–32k tokens via many calls / verbose outputs, each with a
  functional success check; **≥2 need a detail from early in the session** (lost-in-the-middle).
- Hold out and freeze a test split before optimizing. Every lineage step is measured on the **same** test split.
- Demo must use a task **outside the trace set**.

## Metric definitions (use exactly these)
- **Per-turn latency** = tool output available → next call emitted; decomposed into prefill / decode / tool.
- **Cold time to first call** (process start, model load from storage) and **warm** time to first call.
- **Call validity** = well-formed call, to an existing tool, with schema-valid arguments.
- Session success, peak memory, **energy per session**, thermal state (temp + `get_throttled`).
- Report **call validity and session success separately** (a method can keep one and damage the other).
- Power must be reported in every result alongside throughput, peak memory and task metrics.

## Hardware / measurement rules
- Pi 5 8 GB, Cortex-A76 @2.4 GHz, Armv8.2-A, NEON + dotprod, **no i8mm, no SVE, no BF16 instructions**.
- Accuracy/end-task eval MAY run on the host with identical weights and pipeline. Latency, memory, power, thermals
  MUST be measured on the Pi. Spot-check accuracy on the Pi per kept config (ARM/x86 kernels differ).
- Power: separate process polling `vcgencmd pmic_read_adc` (Σ V×I over rails), integrate over **steady-state
  windows**; log `measure_temp` and `get_throttled`; flag throttled runs. (`pi/power_logger.py`)
- Do not run heavy tools (incl. Claude Code, VS Code server) on the Pi during measurements.
- Record storage type (SD vs NVMe/USB) — affects cold start.
- Reproducibility: record llama.cpp commit (our fork), build flags, GGUF formats, model files, quant settings,
  OS/kernel, governor — with every result.

## Required tasks (spec numbering)
1. Tool subset + long tasks + test split. 2. Client harness (per-turn tokens sent & reprocessed, prefill/decode
time, tool time, call validity). 3. Baseline characterization: prefill/decode throughput at ≥3 context lengths;
memory breakdown; bandwidth-bound check (bytes read/token × tok/s vs measured bandwidth, e.g. STREAM);
per-turn and per-session wall clock; gap between single-turn accuracy and session success **with cause tested by
experiment**. 4. Runtime (required): native compile, threads, core pinning; persistent llama-server with prompt
caching so each turn processes only new tokens; verify chat template renders earlier turns identically.
Optional: grammar/JSON-schema constrained decoding (measure call validity + decode speed); speculative decoding
(prompt-lookup suits copied args; EAGLE-3 native). 5. Quantization (required): ≥2 GGUF weight formats; imatrix on
own traces vs generic text; KV-cache quantization checked on early-detail tasks; expected to go beyond stock
(mixed precision, KIVI-style KV). Report quality AND throughput/memory. Optional: size selection under equal
memory. 6. Further compression (≥1): LoRA distillation from Qwen3-8B traces (leading candidate) / AWQ or rotations
folded into weights (compare vs plain quant at same format) / structured pruning + recovery (must still convert to
GGUF). 7. Context management (≥1): tool-output filtering (preferred, keeps cached prefix stable) / per-turn schema
retrieval (breaks caching — measure trade-off) / summarization / attention sinks; re-check early-detail tasks.
Optional operating-point sweep of context budget vs success/latency/energy. 8. Integration: CLI or llama-server
web UI, live demo on unseen task, turn latency decomposed, cold start measured.

## Lineage rules
- Each change applied on top of the **last accepted** config → one chain from baseline to final stack.
- Every step: (a) motivating measurement, (b) exact change (reproducible by another group), (c) delta on **every**
  metric, (d) why (profiles, memory layout, arithmetic). Mark kept/discarded with reason; discarded stay in table.
- Baseline must be run on the Pi through the harness on the held-out test split and fully characterized **before
  any optimization**.
- Deliverables: per-change metric table, Pareto plots, documented trace set + harness, reproducible build, live demo.

## Known pitfalls
- **Qwen3 chat template strips `<think>` from earlier assistant turns** → re-rendered history differs from the
  cached prefix and silently breaks prompt caching. Use `/no_think` or strip consistently in the client.
- llama-server reuses cached prefixes by default → baseline must disable it.
- Stateless baseline is very slow (full re-prefill each turn); budget days for the baseline test-split run.
- Check which Q4/Q8 repack kernels llama.cpp dispatches on the A76 (no i8mm).
- Validate the PSU (`get_throttled` must be 0x0) and fan before trusting any number.
- PMIC rail sum under-reads wall power (excludes 5 V USB/fan passthrough, PMIC losses): consistent, label it.

## Workflow
- Laptop = dev machine (this repo, conversion, quality eval). Pi = headless measurement box over SSH (`ssh pi`).
- Develop harness against Qwen3-0.6B on host for speed; real runs use 1.7B+.
- One JSON line per turn + per-session summary, same format on host and Pi.
- User works step by step and must be able to defend every decision in presentations/viva (any team member can
  be asked) — explain the why of each step, don't batch many phases at once.

## Repo layout
```
llama.cpp/   fork (submodule, pinned)
harness/     client, metrics, call validity
tasks/       BFCL subset, long tasks, success checks
pi/          setup checks, power logger, llama-bench runner
results/     run logs + lineage table
docs/        A1_spec.txt (verbatim spec)
report/      conference template; sections: Abstract, Intro, Lit Review, Project Overview, Problem
             Formulation, Methodology, Results, Discussion, Conclusion
```

## Deadlines and grading
- Presentation 1 (2026-11-29): tool subset, trace set, harness; baseline characterized on the Pi.
- Presentation 2 (2026-12-06): prompt caching; weight + KV-cache quantization.
- Final + demo + viva (2026-12-20): further compression, context management, integration, demo.
- Code + report (2026-12-24).
- Grading: report+code 10%, final presentation+viva 10% (individual), weekly presentations 5% + 5%.
