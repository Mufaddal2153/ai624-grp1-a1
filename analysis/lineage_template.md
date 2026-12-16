# Improvement lineage — AI624 A1 (Qwen3-1.7B on Raspberry Pi 5)

Each step is applied to the **last accepted config**. Latency, memory, power and thermals are measured on the Pi.
Accuracy comes from the host (same GGUF, same harness, same llama.cpp commit) and is checked against the Pi on
every task both ran (spot-check table below). **Every number in this file is generated** by
`py -3 analysis/lineage.py` from `results/runs/`, `results/bench/` and `results/memory_breakdown_*.log`. The prose
lives in `analysis/lineage_template.md`. Do not edit numbers here by hand: re-run the script.

**Shared settings for all steps:** llama.cpp `b12032-dde879bc4`, `-c 16384 -t 4 -np 1 --jinja --cache-ram 0`, F16 KV
cache, temperature 0, seed 624, n_predict 512, max 20 steps per turn, `enable_thinking=False`. Pi: 4 threads, all
4 A76 cores, governor `performance`, models on the microSD card (all runs up to 2026-12-06), PMIC rail power (reads
below wall power, consistent between steps).

**Step order.** S2a was found and measured after S3, so it is applied **on top of S3** (Q8_0 + caching +
append-only prompts). The name S2a says what it fixes (the S2 cache), the position says where it was measured.
A reference run of the same fix directly on S2 (F16) is in the side tables as "S2a-F16"; it is not a lineage step.

> **Coverage caveat.** The Pi runs cover 5 of the 15 frozen test tasks (101, 111, 113, 120, 130). None of the custom
> 16k–32k / early-detail tasks have run on the Pi yet. A full BF16 baseline rerun on the Pi was not feasible: the
> measured S0 wall clock is {{v:S0.h_per_task_mean}} h per task on average (median {{v:S0.h_per_task_median}} h, range
> {{v:S0.h_per_task_min}}–{{v:S0.h_per_task_max}} h), so the other 10 tasks would take about {{v:S0.h_rest_est}} h at the
> mean, and 4 of them are the long custom tasks. Accuracy on the full split comes from the host. That is valid
> because the Pi and host agree task by task (next section).

## Pi lineage (tasks 101, 111, 113, 120, 130)

{{PI_TABLE}}

Turn acc = per-turn correct / turns (BFCL checker). Validity = valid calls / calls. Overflows = sessions that hit
the 16k context limit (on the Pi tasks, the last call before every overflow is {{v:pi.overflow_tools}}; one long-context `get_stock_info` output is 31,665 tokens, measured in Milestone 1). Mean W = energy / wall time.

## Host accuracy (frozen test split, 15 tasks)

{{HOST_TABLE}}

The S3 host twin is the **stateless** Q8_0 run (no host run of Q8_0 + cache without append exists). Without append
mode the prompt is the same full re-render with or without the cache, so the trajectory is the same. The S3 row of
the spot check below confirms this.

## Pi vs host spot check (spec: spot-check accuracy on the Pi per kept config)

{{SPOT_TABLE}}

**What this shows.** For every Pi run and its host twin, per-turn correctness and the error type agree in
**{{v:spot.ptc}}/{{v:spot.n}}** task pairs across {{v:spot.runs}} Pi runs, and the call route is identical in
{{v:spot.route}}/{{v:spot.n}}. Generated token counts are identical in {{v:spot.gen_eq}}/{{v:spot.n}} pairs. The rest
differ by at most {{v:spot.gen_max}}, always in the length of a prose answer, never in a call. ARM (NEON/dotprod)
and x86 kernels round differently, so small token-level drift is expected; it never changed a decision on these
tasks. This is why we combine them: the **host gives accuracy on the full 15-task split**, and the **Pi gives
latency, energy, memory and thermals on 5 tasks**. Caveat: agreement is only checked on the 5 Pi tasks; nothing
here proves it for the custom 16k–32k tasks.

## Prompt-cache efficiency

{{CACHE_TABLE}}

Truly new tokens = this step's prompt minus (previous prompt + previous output), i.e. the tool result and template
tail that must be prefilled anyway. Avoidable re-prefill = processed − truly new.

### Prefill speed depends on how many new tokens a step has

{{PREFILL_REGIME}}

Cached steps that process **≤{{v:regime.small_max}} new tokens** run at {{v:regime.small_3k}} t/s at depth 3–4k and
{{v:regime.small_5k}} t/s at ≥5k (pooled over the four cached Pi runs). Steps with **≥{{v:regime.large_min}}** run at
{{v:regime.large_3k}} / {{v:regime.large_5k}} t/s. The pattern is the same for F16 and Q8_0, so it is not the Q8_0
repack. In the slow regime the cost per token is roughly constant and grows with depth. It behaves as if each token
were processed on its own. We have not yet identified the kernel path (see "Next candidates"). This matters for S2a,
which makes most per-step prefills small.

## Microbenchmarks (llama-bench on the Pi, 4 threads, F16 KV, pp128 / tg32)

{{MICROBENCH}}

Effective bandwidth = model bytes × tg tok/s (each decoded token reads all weights; Qwen3-1.7B ties the output
matrix to the embedding, so the whole file is read). `bench/f16_20261205_154303` is an aborted run (SIGINT) and is
excluded. Mean W covers the whole bench window (load + depth fills + reps), not decode alone.

Memory (llama-server `-lv 4` breakdown at 16k context):

{{MEMORY}}

## Step notes: (a) motivation, (b) exact change, (c) delta, (d) why

### S0: Baseline (BF16, stateless, no prompt cache)
Fully characterized in Milestone 1. On the 5 Pi tasks it took {{v:S0.wall}} s and {{v:S0.energy_kj}} kJ.
{{v:S0.prefill_share}} of the wall time is prefill, because the full history is re-sent and re-processed every step.
Cold time to first call: {{v:S0.cold}} s.

### S1: Convert weights BF16 → F16. **Kept.**
- **(a)** BF16 prefill ran at {{v:mb.bf16_pp}} tok/s, and decode reached only {{v:mb.bf16_bw}} GB/s effective, about a
  third of what F16 decode later reaches ({{v:mb.f16_bw}} GB/s). So BF16 decode was not limited by memory but by
  compute.
- **(b)** `models/Qwen3-1.7B-F16.gguf`, converted from the same Hugging Face checkpoint with
  `convert_hf_to_gguf.py --outtype f16` (exact command and evidence under "Model files"). Same file size as BF16,
  same runtime flags.
- **(c)**

{{DELTA:S1}}

  Wall time {{v:S1.wall_x}}, energy {{v:S1.energy_kj_x}}, prefill time {{v:S1.prefill_x}}, decode time
  {{v:S1.decode_x}}. Session results identical on the Pi. Host: same success and per-turn accuracy, but generated
  token counts differ on {{v:S1.host_gen_changed}} of {{v:host.n}} sessions ({{v:S1.host_route_changed}} with a different
  call route). Mean power {{v:S0.mean_w}} → {{v:S1.mean_w}} W, Tmax {{v:S0.tmax}} → {{v:S1.tmax}} °C (no throttling).
  Peak RSS {{v:S0.peak_rss_gib}} → {{v:S1.peak_rss_gib}} GiB. Cold time to first call {{v:S0.cold}} s → {{v:S1.cold}} s.
- **(d)** The Cortex-A76 has native FP16 SIMD (`FP16_VA = 1` in system_info) but no BF16 instructions (Armv8.2-A
  without the BF16 extension), so every BF16 weight is converted to F32 in software before use. F16 uses the
  native NEON FP16 / F16→F32 kernels.
- **Open:** F16 has a 5-bit exponent (max 65504), BF16 has 8 bits, so the conversion can lose information. Still to
  do: count weights outside the F16 range or flushed to subnormals, and run a KL-divergence check against BF16 logits.

### S2: Persistent llama-server with prompt caching. **Kept.**
- **(a)** S1 still spent {{v:S1.prefill_share}} of wall time in prefill. Prompt tokens processed grow quadratically
  with steps, because the stateless client re-sends the whole history.
- **(b)** `harness.run --cache-prompt`, which sends `cache_prompt: true` and `id_slot: 0` to the same server process
  for all tasks.
- **(c)**

{{DELTA:S2}}

  Outputs identical to S1 on the Pi ({{v:S2.same_outputs}} steps with byte-identical output). Mean power drops because
  the workload is now mostly decode ({{v:S2.decode_share}} of wall time), which is memory-bound and draws less power
  than compute-bound prefill.
- **(d)** Each step now prefills only the new tokens, plus whatever the server cannot match in its cache. The
  tool-schema system prompt (the first prompt of a task is ≥{{v:sys_prompt_tok}} tokens, almost all of it shared) stays cached between tasks, so warm time to first call is
  {{v:S2.warm_first}} s for the first task of a run and {{v:S2.warm_later}} s for later ones. **Report these two cases
  separately.**
- **Defect found (fixed in S2a):** the cached prefix diverges on **{{v:S2.c_div}} of {{v:S2.c_n}}** steps after the first, and
  {{v:S2.c_avoid}} tokens ({{v:S2.c_avoid_pct}} of processed) are avoidable re-prefill (cache table).

### S3: Q8_0 weights (on top of S2). **Kept, provisional.**
- **(a)** With S2, decode is {{v:S2.decode_share}} of wall time, and llama-bench shows decode tracks bytes read at
  short context (F16 and Q8_0 both reach ~{{v:mb.q8_bw}} GB/s effective).
- **(b)** Stock Q8_0, no imatrix: `llama-quantize models/Qwen3-1.7B-F16.gguf models/Qwen3-1.7B-Q8_0.gguf Q8_0`
  (see "Model files").
- **(c)**

{{DELTA:S3}}

  llama-bench: decode {{v:mb.q8_tg_x}}× faster at depth 0 ({{v:mb.q8_tg}} vs {{v:mb.f16_tg}} tok/s), prefill
  {{v:mb.q8_pp_x}}× faster. Host accuracy: {{v:HS3.ok}} sessions, {{v:HS3.turn}} turns, same as F16; validity
  {{v:HS3.valid}}. Peak RSS falls only {{v:S3.rss_drop}} GiB although the file is {{v:mb.saving_gib}} GiB smaller (see below). Server load time
  {{v:S2.ready}} s → {{v:S3.ready}} s, because of the Q8_0 repack.
- **Why end-to-end wall time barely moved ({{v:S3.dwall}} s) although decode is {{v:mb.q8_tg_x}}× faster.** Q8_0 generated
  {{v:S3.generated}} tokens vs {{v:S2.generated}} for F16. Per task:

{{ROUTES:S3}}

  - **Speed effect (same-route tasks {{v:S3.same_tasks}}):** wall {{v:S3.same_wall}}, energy {{v:S3.same_energy}}, session
    decode {{v:S3.same_dec_tps}} tok/s = {{v:S3.same_dec_x}}×. That is less than the {{v:mb.q8_tg_x}}× at depth 0, but it
    matches llama-bench at depth 4096 ({{v:mb.q8_tg4k_x}}×). Sessions decode at 3–7k context, where attention over the
    KV cache (unchanged, F16) takes a large share of each token.
  - **Behaviour effect (task {{v:S3.changed_tasks}}):** at {{v:S3.t120.div}}, with the **same** prompt (tokens {{v:S3.t120.div_p}}),
    F16 chose *{{v:S3.t120.div_a}}* (a ~31k-token output → context overflow, session over) and Q8_0 chose
    *{{v:S3.t120.div_b}}*, so the session ran on: generated {{v:S3.t120.gen}}, wall {{v:S3.t120.wall}}
    ({{v:S3.t120.dwall}} s). The host Q8_0 run takes the same route, so the flip comes from Q8_0 rounding (a near-tie in
    the logits at a decision step), not from the ARM kernels. It is still a failed task either way.
  - Inside the same-route group there is a smaller behaviour effect in Q8_0's favour: on task 130, F16's long
    answer hit the {{v:S2.t130.big_gen}}-token cap (stop={{v:S2.t130.big_stop}}, {{v:S2.t130.big_time}} s), while Q8_0 stopped
    at {{v:S3.t130.same_gen}} tokens. Net: same-route {{v:S3.dwall_same}} s, changed-route {{v:S3.dwall_changed}} s.
- **(d)** Q8_0 halves the weight bytes ({{v:mb.size_ratio}}× smaller file), and decode runs at the same effective
  bandwidth, so the depth-0 gain is the byte reduction. At depth 4096, decode drops {{v:mb.f16_tg_drop4k}} (F16) /
  {{v:mb.q8_tg_drop4k}} (Q8_0), but bytes read per token only grow by the KV cache: {{v:kv.4k_mib}} MiB at 4096 tokens ({{v:kv.per_tok_kib}} KiB/token),
  i.e. +{{v:kv.4k_f16_pct}} (F16) / +{{v:kv.4k_q8_pct}} (Q8_0) on top of the weights. So long-context decode is dominated by
  attention compute, not bandwidth. This motivates the KV / flash-attention work.
- **Why provisional:** (1) accuracy cannot separate the configs, because {{v:HS3.ovf}} (Q8_0) / {{v:HS2.ovf}} (F16) of 15 host sessions overflow the context
  before quantization matters. Use oracle-replay per-turn accuracy and/or `llama-perplexity --kl-divergence`.
  (2) Peak RSS (VmHWM) counts the mmapped Q8_0 file pages ({{v:mem.q8_host_model}} MiB stay in the Host buffer)
  *and* the {{v:mem.q8_repack}} MiB repacked copy. Re-measure with `--no-mmap` or report RssAnon.

### S2a: Append-only prompts (fix for the cache divergence), on top of S3. **Kept.**
- **(a) Motivation.** In S3, **{{v:S3.c_div}} of {{v:S3.c_n}}** steps after the first have `prefix_identical=false`, and
  {{v:S3.c_avoid}} tokens ({{v:S3.c_avoid_pct}} of processed) are avoidable re-prefill. Every divergence is at the
  start of an earlier assistant turn: the cached prompt has `<think>…` there, the re-render goes straight to the
  output (`hink>` vs `ool_call>` for a call, `<think>` vs the first word for an answer). With `enable_thinking=False`, the generation prompt ends in an empty `<think>\n\n</think>\n\n` block,
  so the model writes its output right after that block. When the client re-sends the history, the Qwen3 chat template
  re-renders earlier assistant turns **without** that block. The re-rendered prompt
  therefore no longer starts with the cached tokens, and the server has to re-prefill from that point.
- **(b) Change.** `harness/run.py --append-prompt` (with `--cache-prompt`). Next prompt = previous prompt + previous
  output + the tail the template renders after that output (`splice_prompt`). If the output cannot be located, it
  falls back to a full render, logged as `prompt_mode=rendered_fallback` ({{v:S2a.fallbacks}} fallbacks in the S2a Pi and host runs). Pi command:
  `python3 -m harness.run --split <5 tasks> --tag q8-cache-append --model models/Qwen3-1.7B-Q8_0.gguf --server-bin
  llama.cpp/build/bin/llama-server --ctx 16384 --threads 4 --power --cache-prompt --append-prompt --server-args
  "--cache-ram 0"`.
- **(c) Delta (Pi, 5 tasks), every metric:**

{{DELTA:S2a}}

  Host (15 tasks): sessions {{v:HS3.ok}} → {{v:HS2a.ok}}, per-turn {{v:HS3.turn}} → {{v:HS2a.turn}}, validity
  {{v:HS3.valid}} → {{v:HS2a.valid}}, overflows {{v:HS3.ovf}} → {{v:HS2a.ovf}}.
- **(d) Why. The fix works, but two other effects hide it in the wall-clock totals.**
  1. **Caching effect (what the fix is for).** All **{{v:S2a.c_ident}} of {{v:S2a.c_n}}** steps after the first now reuse the
     cached prefix (was {{v:S3.c_ident}} of {{v:S3.c_n}}). Prompt tokens processed {{v:S3.processed}} → {{v:S2a.processed}}.
     Avoidable re-prefill {{v:S3.c_avoid}} ({{v:S3.c_avoid_pct}}) → {{v:S2a.c_avoid}} ({{v:S2a.c_avoid_pct}}). Of that residual,
     {{v:S2a.extra_one}} of {{v:S2a.extra_n}} steps re-process exactly 1 token (the server always re-evaluates the last
     prompt token). The rest is one step: {{v:S2a.extra_big}}. Its text prefix matched, but the 512-token output
     that was cut off at the cap most likely re-tokenizes differently from the tokens the model generated (not yet
     verified with `/tokenize`). On the tasks whose route did not change, the fix alone:

{{MATCHED:S2a}}

     Re-prefill went to ~0 as intended, **but prefill time on those steps went up**. The fix turns a step's
     prefill from "new tokens + a re-rendered tail" (fast regime) into "new tokens only"
     (often below the threshold, slow regime; see the prefill-speed table). {{v:S2a.small_share}} of S2a's cached steps are in the slow
     regime vs {{v:S3.small_share}} in S3. So on this hardware and build, fewer prefill tokens does not yet mean
     less prefill time. That is a kernel problem, not a caching problem (next candidate 1).
  2. **Behaviour effect (deterministic trajectory change).** Earlier assistant turns now keep their empty think
     block, so from the second step on the model's input differs from S3 by {{v:S2a.think_tokens}} tokens per earlier assistant turn.
     At temperature 0, that changes the trajectory deterministically on {{v:S2a.changed_tasks}}, and it changes the
     same way on the Pi and the host:
     - **Task 113** (the wall-time increase): at {{v:S2a.t113.div}} (prompt {{v:S2a.t113.div_p}} tokens), S3 chose
       *{{v:S2a.t113.div_a}}*, S2a chose *{{v:S2a.t113.div_b}}*. In long-context mode the watchlist is huge, so the next
       step ({{v:S2a.t113.big_step}}) prefilled {{v:S2a.t113.big_proc}} new tokens and then listed tickers until it hit
       the {{v:S2a.t113.big_gen}}-token cap (stop={{v:S2a.t113.big_stop}}), {{v:S2a.t113.big_time}} s for that one step.
       Generated {{v:S2a.t113.gen}}, wall {{v:S2a.t113.wall}} ({{v:S2a.t113.dwall}} s). Still overflows a turn later, as before.
     - **Task 120** (the other direction): at {{v:S2a.t120.div}}, S3's *{{v:S2a.t120.div_a}}* became
       *{{v:S2a.t120.div_b}}*, i.e. the same choice F16 made in S2, which overflows. Generated {{v:S2a.t120.gen}},
       wall {{v:S2a.t120.wall}} ({{v:S2a.t120.dwall}} s), error {{v:S2a.t120.ovf}}.
     - Same-route tasks ({{v:S2a.same_tasks}}) changed only answer lengths: wall {{v:S2a.same_wall}}.
     Net: changed-route tasks {{v:S2a.dwall_changed}} s + same-route tasks {{v:S2a.dwall_same}} s = {{v:S2a.dwall}} s.
     The same task-113 change happens on F16 (S2a-F16 reference: {{v:S2a-F16.t113.div}}, {{v:S2a-F16.t113.div_a}} →
     {{v:S2a-F16.t113.div_b}}), so the prompt causes it, not Q8_0. On the host,
     {{v:S2a.host_route_changed}} of 15 tasks change route. Per-turn correctness changes on
     {{v:S2a.host_ptc_changed}}, which cancel exactly in the total:

{{HOST_CHANGES:S3>S2a}}

  3. Peak RSS {{v:S3.peak_rss_gib}} → {{v:S2a.peak_rss_gib}} GiB is consistent with the largest prompt growing from {{v:S3.max_prompt}}
     tokens (S3) to {{v:S2a.max_prompt}} tokens (S2a, task 113), which touches more KV-cache pages. This has not been checked separately.
- **Verdict: KEPT.** It fixes a real bug: the client was sending a prompt that differed from what the model
  had actually seen, which defeated the prefix cache on every step. S2a keeps the history exactly as generated
  (prefix reuse {{v:S3.c_ident}}/{{v:S3.c_n}} → {{v:S2a.c_ident}}/{{v:S2a.c_n}}, avoidable re-prefill {{v:S3.c_avoid_pct}} →
  {{v:S2a.c_avoid_pct}}). Accuracy is unchanged in total on both Pi and host. The {{v:S2a.wall_pct}} wall time /
  {{v:S2a.energy_kj_pct}} energy on the 5 Pi tasks comes from (i) two trajectory changes, one in each direction, which
  a 5-task sample cannot average out, and (ii) the small-batch prefill slow path, which turns the token saving into a
  time loss. The time benefit of the fix only shows once (ii) is fixed. **Say this explicitly in the viva:** S2a is
  kept for correctness and cache reuse, not because it made the 5 Pi tasks faster (it did not).

### S4: Threads and core pinning (Night 0, 2026-12-16). **Kept: 3 threads, unpinned (Pi harness confirmation pending).**
- **(a)** The S0–S2a runs all used `-t 4` on all 4 cores, never measured against alternatives. Decode is
  bandwidth-bound at short context, so fewer threads might reach the same tok/s at lower power.
- **(b)** Night 0 (`pi/night0.sh`), Q8_0: llama-bench pp/tg at depth 0 and 4096 for `-t 1/2/3/4` and `-t 3` pinned to
  cores 1–3 (`taskset -c 1-3`); decode-only runs (`-p 0 -n 256 -r 3`, depth 0) for the same settings.
- **Keep rule (fixed before seeing the data):** keep the setting with the lowest decode J/token (decode-only run:
  mean W / tg tok/s) if its tg tok/s is within 5% of the fastest; otherwise keep the fastest. Caveat: the energy
  window of a decode-only run also covers model load (~20 s of ~3 min), so J/token is slightly overstated, by about
  the same amount for every setting.
- **Flaw found in the rule (after the data):** at depth 0 decode is flat across thread counts, so the rule favours
  the fewest threads, but sessions decode at 3–7k tokens of context, where few threads are much slower (depth check
  below the table). The depth-0 verdict is reported as the pre-registered result; the depth-4096 verdict is the one
  applied, and the change of rule is stated as such. Pinning to cores 1–3 changes nothing measurable.
- **(b) Exact change kept:** llama-server `-t 3` (harness `--threads 3`), no `taskset`. Everything else as S2a.
- **(c) Delta:** in the table and the "Kept" line below it (llama-bench, Q8_0). At session context (4096) speed is
  within run-to-run noise of 4 threads; power and energy per token are lower in every run.
- **(d) Why.** Decode is bandwidth-bound, and 3 cores already saturate the memory bus, so a 4th thread adds power but
  almost no speed. llama.cpp threads synchronise after every op, so the slowest thread sets the pace; with 4 threads
  on 4 cores one thread always shares its core with the OS, the power logger and (in real runs) the harness client.
  That straggler effect is the likely reason 4 threads is *slower* than 3 at depth 0 (prefill above all); it is a
  plausible mechanism, not a measured one. With 3 threads the 4th core absorbs the background work.
- **Status:** kept on bench evidence; to be confirmed by a Pi harness run with `--threads 3` (per-turn latency and
  energy vs S2a), run on its own, before flash attention off is tested on top of it (S4b), so the two effects stay
  separate. If per-turn latency is worse than S2a, S4 reverts to 4 threads and that is reported.

{{S4_TABLE}}

### Night 0: KV-cache type and flash attention (llama-bench on the Pi)
Q8_0 weights, 4 threads, pp512 / tg128, one rep per depth. "Exit 137" = killed by the kernel (out of memory);
"Exit 143" = stopped by us (SIGTERM). Peak
RSS counts the mmapped model file as well as its repacked copy (see S3), so it overstates what a `--no-mmap` server needs.

{{KV_TABLE}}

- **Flash attention is the default (`-fa auto` resolves to on on this CPU) and every S0–S2a run used it.** Compare
  the `kv-fa0-f16` and `kv-fa1-f16` rows: prefill is about the same, decode at long context is much slower with it on.
  This is the motivation for an S4b step (flash attention off), to be confirmed in a Pi harness run.
- The 32k rows are the memory side of the "custom tasks at 32k" option (Story X) and of S8 (KV-cache quantization).
  At depth 28,672 with flash attention on, f16 KV ran out of memory while filling the context. q8_0 KV fit, with peak RSS
  held flat for the whole run, but had not finished filling 28,672 tokens when we stopped it after almost 4 h
  (average fill under 2.1 tok/s; llama-bench fills each depth once and reuses it for pp and tg). So q8_0 KV solves
  the 32k memory problem but is far too slow there on the A76. That speed result is the main input for S8, and it
  points to keeping contexts under 16k (S5b) instead of running at 32k.

### S5a: Tool-output compaction, numeric lists (host accuracy; Pi run pending)
- **(a) Motivation.** Every config S0–S2a has the same host accuracy, because the same turns overflow 16k. With the
  answer-key history (oracle, no generation), most of those turns do not fit even when the model makes no mistake
  (first row below); the cause is the long-context `get_stock_info` output (two 2,000-float moving-average arrays).
- **(b) Change.** `harness/compact.py`, `--compact-outputs`: any list of more than 8 numbers is replaced by a summary
  (count, first/last 3, min, max, mean). Other outputs are byte-identical. The raw output is still logged
  (`tool_chars_raw` vs `tool_chars_shown`). Applied in the client, after the tool runs and before the output is
  appended, so the cached prefix stays stable.

{{ORACLE_SIZES}}

- **(c) Host delta (frozen test split), S2a → S5a:** host table above; per task:

{{HOST_CHANGES:S2a>S5a}}

- **(d) Why.** The numbers the agent needs (price, volume) are scalar fields and stay; the 4,000 moving-average
  floats are never used by the answer key. The custom tasks do not change at all: their size comes from long lists
  of ticker strings, which S5a does not touch (motivation for S5b). Prompt tokens processed go *up*, because
  sessions that used to end at the first overflow now run to the end.
- **Order effect check (`--cold-task-start`) and CPU vs GPU.** With a persistent server, a task's first request
  reuses the previous task's cached system prompt, so results depended slightly on task order (wording changed, not
  scores). `--cold-task-start` removes that. The comparison below covers the warm CPU run, a cold CPU re-run (stopped
  after 5 tasks) and the cold run on the Arc GPU, which is used for host accuracy from S5b on if the scores agree:

{{GPU_VS_CPU}}

### S5b: List cap 32 on top of S5a (host accuracy on the Arc GPU; Pi run pending). **Kept.**
- **(a) Motivation (dev only).** After S5a, every remaining overflow on dev came from long string lists
  (`get_watchlist`, `get_available_stocks`, ~1,000 padded symbols each), and the custom tasks did not change at all
  (oracle sizes above: S5a leaves the custom tasks over 16k).
- **(b) Change.** `--compact-outputs --compact-lists 32`: any list with more than 32 items keeps its first 29 items,
  a marker `"... N more items omitted (list has M items) ..."` and its last 3. Cap chosen on dev before any test run
  (`analysis/cap_check.py`: caps 8–64 hide no value the answer key later uses, caps 3–4 do, so the checker works;
  every needed item sits in the first 5 entries, because BFCL's long-context mode puts the real entries first).
  Pre-registration, keep rule and its amendment (move to the GPU): `results/s5b_preregistration.md`.
- **Dev check (design only; S5a ran on CPU/warm, S5b on GPU/cold, so backend and cap both differ):**

{{DEV_TABLE}}

- **(c) Test delta, S5a → S5b, both on the Arc GPU with cold task start** (host table above; per task):

{{HOST_CHANGES:S5a-GPU>S5b}}

- **Keep rule result:** sessions, correct turns and the early-detail tasks 01/02 (no turn lost) all pass → **kept**.
- **(d) Why.** The custom tasks now fit in 16k, so they run to the end; both early-detail tasks keep their early detail.
  BFCL is unchanged except task 141: after the capped `get_watchlist`, the model's reply listing the watchlist
  changes, the route diverges and two later turns are lost. That is a real side effect of hiding list items the user
  asked to see, not noise. Prompt tokens processed fall because the lists are shorter. **Limits:** the cap is safe
  here because of where BFCL puts real entries; task 120 still overflows, now on `get_order_details` (a ~7k-character
  company description per call, which neither rule touches) — the motivation for a possible S5c.

## Model files (exact commands)

| File | Made with | Evidence |
|---|---|---|
| `Qwen3-1.7B-BF16.gguf` (4,069,679,488 B) | `python convert_hf_to_gguf.py <Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e> --outtype bf16 --outfile models/Qwen3-1.7B-BF16.gguf` | `results/setup_log.md` (2026-11-08); `general.file_type=32` (MOSTLY_BF16), 198 BF16 + 113 F32 tensors |
| `Qwen3-1.7B-F16.gguf` (4,069,679,488 B) | `python convert_hf_to_gguf.py <same checkpoint and revision> --outtype f16 --outfile models/Qwen3-1.7B-F16.gguf` | GGUF header: `general.file_type=1` (MOSTLY_F16), 198 F16 + 113 F32 tensors. Same key order as the BF16 file: `file_type` sits before the `tokenizer.*` keys, where `convert_hf_to_gguf.py` writes it. `llama-quantize` moves `quantization_version` and `file_type` to the end (as in the Q8_0 file), so the F16 file was not made by `llama-quantize … F16` |
| `Qwen3-1.7B-Q8_0.gguf` (2,165,039,488 B) | `llama-quantize models/Qwen3-1.7B-F16.gguf models/Qwen3-1.7B-Q8_0.gguf Q8_0` | GGUF header: `general.file_type=7` (MOSTLY_Q8_0), 198 Q8_0 + 113 F32 tensors, `quantization_version` and `file_type` at the end (the `llama-quantize` signature), no `quantize.imatrix.*` keys (no imatrix) |

The F16 and Q8_0 files were made on a teammate's laptop and copied to the Pi (their paths `D:\MSAI\…` appear in the
host run logs). The exact command lines were not recorded: they are not in this laptop's shell history, the Pi's
`~/.bash_history` or `results/setup_log.md`. The commands above are **reconstructed** from the GGUF metadata (read
from the files on the Pi) at llama.cpp `b12032-dde879bc4`. One point cannot be recovered from the metadata: whether
Q8_0 was quantized from the F16 or the BF16 GGUF. Every BF16 value in the normal F16 range is exactly
representable in F16, so the two inputs give the same Q8_0 blocks except for weights outside the F16 range.
**TODO (after Night 0, when the Pi is idle):** record `sha256sum models/Qwen3-1.7B-{F16,Q8_0}.gguf` here and
rebuild both files on the laptop with the commands above to check that they match.

## Next candidates (measured motivation)
1. **Small-batch prefill slow path.** Cached steps with ≤{{v:regime.small_max}} new tokens prefill at {{v:regime.small_3k}} t/s (3–4k depth)
   / {{v:regime.small_5k}} t/s (≥5k), vs {{v:regime.large_3k}} t/s for ≥{{v:regime.large_min}} tokens (prefill-speed table), for both F16 and Q8_0. In S2a this
   costs {{v:S2a.small_sec}} s over {{v:S2a.small_n}} steps. Find the cause first: llama-bench `-p 16,32,48,64,65,96,128` at
   `-d 3072,5120`, with `-fa 0/1` and different `-ub`. Then fix it (kernel/attention path or batch setting).
   This is what turns S2a's token savings into time savings.
2. **Answer-step decode:** {{v:S2a.answer_share}} of S2a decode time is spent on final-answer prose (not scored by BFCL).
   In S2a, task 113 spent {{v:S2a.t113.big_time}} s on one answer step: prefilling the watchlist, then listing its
   tickers up to the 512-token cap. Options: lower
   n_predict on answer steps, an instruction to answer briefly, grammar-constrained calls.
3. **Long-context decode:** Night 0 runs `-fa 0/1` and `-ctk/-ctv q8_0` at depth 0/8k/15k (+28k).
4. **Re-tokenization residual:** send token IDs instead of text for spliced prompts, so a cut-off output cannot
   re-tokenize differently ({{v:S2a.extra_big_sum}} tokens in S2a).
5. **Cold start:** {{v:S2.warm_first}} s of warm time to first call (first task of a run) is mostly prefilling the
   shared system prompt (≥{{v:sys_prompt_tok}} tokens); try saving and restoring
   that cache slot (`--slot-save-path`).
6. **Bandwidth reference:** STREAM (Milestone 1 build) reports 8.5 GB/s, below the ~{{v:mb.q8_bw}} GB/s that decode
   achieves, so that STREAM number is too low. Night 0 re-runs it with `-O3 -march=native -fopenmp`.
