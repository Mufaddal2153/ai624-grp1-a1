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

> **Coverage caveat.** The Pi runs cover 5 of the 15 frozen test tasks (101, 111, 113, 120, 130). From S5a on, two
> custom test tasks also run on the Pi (01, early detail; 03); they are reported separately (S5b notes), so the main
> table stays comparable across all steps. A full BF16 baseline rerun on the Pi was not feasible: the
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

**What this shows.** For every Pi run and its host twin, per-turn correctness agrees in
**{{v:spot.ptc}}/{{v:spot.n}}** task pairs across {{v:spot.runs}} Pi runs, and the error type in
{{v:spot.err}}/{{v:spot.n}} (the one mismatch is in the discarded S7 Q4_K_M run). The call route is identical in
{{v:spot.route}}/{{v:spot.n}} pairs and generated token counts in {{v:spot.gen_eq}}/{{v:spot.n}}; the largest
token-count gap is {{v:spot.gen_max}}. Up to S4b the only difference is a few tokens in the length of a prose answer.
From S8 on, the twins also differ in K-cache type (q8_0 on the Pi, F16 on the S5b host run) and in hardware (Pi CPU
vs Arc GPU, different kernels and rounding), and from S11 speculative drafts change the rounding path again. These
can change the call route: the route differs in 4 of the 7 S7 pairs (Q4_K_M amplifies rounding differences, one
more reason it was discarded), in 1 S8 full-split pair, in 1 of the 7 S11 pairs, in 3 of the 15 final S11
full-split pairs, and in 2 of 7, 2 of 7 and 3 of 15 pairs of the harness steps H3, H3+H1 and the H3+H1 full split
(e.g. a repeated-call loop on task 113 that one machine enters and the other does not). In every one of these pairs the
per-turn score is still the same. This is why we combine them: the **host gives accuracy on every config and the dev
split**, and the **Pi gives latency, energy, memory and thermals**. Coverage: the S8 and S11 full-split Pi runs
cover all 15 frozen test tasks, including the four 16k–32k custom tasks, so the agreement also holds there for
those two configs; earlier steps were checked on 5 or 7 tasks only.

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

### S4: Threads and core pinning (Night 0 bench, Night 1 harness run). **Kept: 3 threads, unpinned.**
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
- **Status:** chosen on bench evidence, then confirmed by a Pi harness run (`s4-t3_n1`, Night 1) on its own, before
  flash attention off was tested on top of it (S4b), so the two effects stay separate.

{{S4_TABLE}}

- **Pi harness confirmation (Night 1, `pi/night1.sh`).** Rule fixed before the run (`pi/night1_decide.py`): keep 3
  threads unless session prefill or decode tok/s is more than 5% below S2a's. Session prefill 19.5 → 19.0 tok/s
  (−2.6%), decode {{v:S2a.dec_tps}} → {{v:S4.dec_tps}} tok/s → **kept**. Every metric on the 5 Pi tasks:

{{DELTA:S4}}

  Same steps, same calls and the same per-turn results as S2a. Wall time {{v:S4.wall_pct}}, energy {{v:S4.energy_kj_pct}},
  in line with the bench (same speed at session context, less power).

### S4b: Flash attention off (Night 1), on top of S4. **Kept.**
- **(a) Motivation.** Night 0 (KV table below): with flash attention on, which is llama.cpp's default (`-fa auto`
  resolves to on; the server logs `Flash Attention enabled`), decode at depth is 2.4× slower at 8k and 2.8× slower at
  15k than with it off, while prefill of a 512-token batch is about the same.
- **(b) Change.** llama-server `-fa off` (harness `--server-args "--cache-ram 0 -fa off"`). Everything else as S4.
- **Keep rule (fixed before the run, `pi/night1_decide.py`):** keep off if session decode tok/s is higher than S4's,
  session prefill tok/s is not more than 5% lower, and correct turns are not fewer. Result: **kept**.
- **(c) Delta, every metric on the 5 Pi tasks:**

{{DELTA:S4b}}

- **(d) Why.** Two separate effects, both from the CPU flash-attention code path (`ggml-cpu/ops.cpp`):
  1. **Decode** has one query per step, so flash attention runs its one-query-at-a-time kernel
     (`flash_attn_ext_f16_one_chunk`), which walks the whole KV cache with vector dot products. With flash attention off,
     attention is two ordinary matrix multiplications (K·Q and V·softmax), which use llama.cpp's optimized NEON
     kernels. Session decode {{v:S4.dec_tps}} → {{v:S4b.dec_tps}} tok/s.
  2. **Small prefill batches.** The fast *tiled* flash-attention kernel is used only for batches of at least
     `GGML_FA_TILE_Q` = 64 queries (`ggml-cpu/common.h`). Smaller batches fall back to the one-query-at-a-time kernel.
     That is exactly the "small-batch slow path" found in S2 (≤{{v:regime.small_max}} new tokens slow, ≥{{v:regime.large_min}} fast; prefill-speed table
     above, rows `s4-t3_n1` and `s4b-fa0_n1`). With flash attention off, the 19 small cached steps in these tasks
     prefill at ~25 tok/s instead of ~5 tok/s, the same speed as large batches. This resolves "next candidate 1"
     below; its cause is now known.
  Peak RSS +0.3 GiB: without flash attention the attention scores of a batch are materialized (KQ matrix), so the
  compute buffer is larger. Mean power rises a little (faster work per second), but energy falls with wall time.
  Accuracy is unchanged on the Pi, and the Pi output matches the S2a host run (flash attention on) in all 5 tasks
  (spot check), so flash attention off does not change the model's choices here. **Consequence for S8:** quantizing
  the V cache requires flash attention in llama.cpp, so after S4b the only S8 candidate that keeps this speed is a
  quantized K cache with 16-bit V.

### Night 0: KV-cache type and flash attention (llama-bench on the Pi)
Q8_0 weights, 4 threads, pp512 / tg128, one rep per depth. "Exit 137" = killed by the kernel (out of memory);
"Exit 143" = stopped by us (SIGTERM). Peak
RSS counts the mmapped model file as well as its repacked copy (see S3), so it overstates what a `--no-mmap` server needs.

{{KV_TABLE}}

- **Flash attention is the default (`-fa auto` resolves to on on this CPU) and every S0–S2a run used it.** Compare
  the `kv-fa0-f16` and `kv-fa1-f16` rows: prefill is about the same, decode at long context is much slower with it on.
  This was the motivation for S4b (flash attention off), confirmed by the Night 1 Pi harness run (S4b notes above).
- **Why the quantized KV rows prefill so slowly.** The fast tiled flash-attention kernel only accepts 16-bit (or 32-bit)
  K and V of the same type. With q8_0 KV every batch falls back to the one-query-at-a-time kernel, which converts each
  cached V row back to float once per query, so the cost per batch grows with batch size × context length. Decode has
  a single query either way and reads fewer bytes with q8_0, which is why q8_0 decode is *faster* than f16 with flash
  attention on (2.32 vs 1.51 tok/s at 8k) while its prefill is about 5× slower. Read from the code; not yet profiled.
- The 32k rows are the memory side of the "custom tasks at 32k" option (Story X) and of S8 (KV-cache quantization).
  At depth 28,672 with flash attention on, f16 KV ran out of memory while filling the context. q8_0 KV fit, with peak RSS
  held flat for the whole run, but had not finished filling 28,672 tokens when we stopped it after almost 4 h
  (average fill under 2.1 tok/s; llama-bench fills each depth once and reuses it for pp and tg). So q8_0 KV solves
  the 32k memory problem but is far too slow there on the A76. That speed result is the main input for S8, and it
  points to keeping contexts under 16k (S5b) instead of running at 32k.

### S5a: Tool-output compaction, numeric lists (host accuracy; Pi run on Night 1, on top of S4b). **Kept.**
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
- **(c) Pi delta (Night 1, `s5a_n1`), every metric on the 5 Pi tasks, S4b → S5a:**

{{DELTA:S5a}}

  On the Pi, task 101 now succeeds (3/3 instead of overflowing at its first step) and two overflows disappear, the
  same changes as on the host. Wall time and energy roughly double. That is not a slowdown: sessions that used to end at
  their first overflow now run all their turns, so there are {{v:S5a.steps}} steps instead of {{v:S4b.steps}}, and prompt
  tokens processed double. Decode speed per token is unchanged ({{v:S4b.dec_tps}} → {{v:S5a.dec_tps}} tok/s).
- **Order effect check (`--cold-task-start`) and CPU vs GPU.** With a persistent server, a task's first request
  reuses the previous task's cached system prompt, so results depended slightly on task order (wording changed, not
  scores). `--cold-task-start` removes that. The comparison below covers the warm CPU run, a cold CPU re-run (stopped
  after 5 tasks) and the cold run on the Arc GPU, which is used for host accuracy from S5b on if the scores agree:

{{GPU_VS_CPU}}

### S5b: List cap 32 on top of S5a (host accuracy on the Arc GPU; Pi run on Night 1). **Kept.**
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
  The rule only checks that no turn correct under S5a is lost. It does not show that the early detail is recalled:
  see the next point.
- **Early-detail turns: reached, but failed in both tasks.** Under S5a, custom 01 and 02 overflowed before their
  last turn, the one that needs the early detail. Under S5b they reach it, and the model gets it wrong in both. Custom 01
  must message Jane the order ID and share count of the order placed in turn 1 (ID 12446, 20 shares). The model sends
  `send_message(receiver_id="jane", message="Order ID: 12345, Number of shares: 20")`. That keeps the share count but takes
  the ID of order 12345, which the user asked about in turn 5, and it skips `get_user_id`. Custom 02 withdraws from the
  wrong balance (80,000 instead of 102,500). The Pi S5b run (`s5b32_n1`) makes the identical custom-01 call. This is a
  recall error by the 1.7B model, not lost context: the session ends at 6.7k tokens and the turn-1 order is still in
  the prompt, about 3,500 tokens back. The model prefers the most recent matching number. **Consequence for S8:**
  the 16-bit KV baseline already fails the early-detail turn itself, so a KV type cannot be judged on "losing" it.
  S8 is judged on the other turns of the early-detail tasks and on the part of the detail recalled correctly
  (custom 01's share count).
- **(d) Why.** The custom tasks now fit in 16k, so they run to the end (and reach their early-detail turn, failed above).
  BFCL is unchanged except task 141: after the capped `get_watchlist`, the model's reply listing the watchlist
  changes, the route diverges and two later turns are lost. That is a real side effect of hiding list items the user
  asked to see, not noise. Prompt tokens processed fall because the lists are shorter. **Limits:** the cap is safe
  here because of where BFCL puts real entries; task 120 still overflows, now on `get_order_details` (a ~7k-character
  company description per call, which neither rule touches) — the motivation for a possible S5c.
- **(c) Pi delta (Night 1, `s5b32_n1`), every metric on the 5 Pi tasks, S5a → S5b:**

{{DELTA:S5b}}

  On the 5 BFCL Pi tasks the cap only matters for task 113 (its watchlist): 394 → 93 s, peak context 8,127 → 3,895
  tokens, same result. Task 120 takes longer (626 → 820 s) because the model repeats `get_order_details` seven times
  before overflowing; it scores 0/3 either way.
- **Custom long tasks on the Pi** (first time any custom task ran on the Pi), S5a vs S5b:

{{PI_CUSTOM}}

  The cap is what lets the custom tasks run: custom 03 goes from 3/8 with an overflow at 16,135 tokens to 8/8 and
  success. Under S5a its three list-reading steps each prefilled ~4,000 new tokens (165, 254 and 354 s, growing with
  depth); under S5b no step of the task prefills more than ~1,600 tokens.
  Custom 01 reaches its last turn and fails it (early-detail note above). Over all 7 tasks, S5b is faster and uses
  less energy than S5a while getting more turns right. These Pi results match the host run turn for turn (spot check).

### S8: q8_0 K cache, V stays F16 (Night 2, on top of S5b). **Kept.**
- **(a) Motivation.** Night 0 showed that a q8_0 KV cache fits where F16 runs out of memory (32k rows of the KV
  table), but only with flash attention, which S4b turned off because it made decode 2.4–2.8× slower. llama.cpp
  requires flash attention for a quantized **V** cache (`llama-context.cpp:4131`), not for a quantized **K** cache.
  So the KV saving still available after S4b is K only: half the cache, from 2 bytes to about 1.06 bytes per value.
- **(b) Change.** llama-server `-ctk q8_0` (harness `--server-args "--cache-ram 0 -fa off -ctk q8_0"`). Everything
  else as S5b. Pi command: `pi/run_one.sh s8-ctkq8_n2 models/Qwen3-1.7B-Q8_0.gguf "--cache-ram 0 -fa off -ctk q8_0"
  <7 tasks> --compact-outputs --compact-lists 32`. Keep rule written before the run in
  `results/overnight_preregistration.md`: turns not fewer than S5b on the 7 Pi tasks, custom 01 keeps its 5 correct
  turns, wall time not more than 5% above S5b.
- **(c) Delta, every metric on the 5 Pi tasks** (the 7-task totals and the custom tasks are in the custom table
  under S5b):

{{DELTA:S8}}

  On all 7 tasks: turns 22/31 → 22/31, sessions 3/7 → 3/7, wall 2,451 → 2,500 s (+2.0%), energy 16.4 → 16.4 kJ,
  peak RSS 5.96 → **5.55 GiB**. The call route is identical to S5b on all 7 tasks; 5 tasks differ only in the
  wording of prose answers. Custom 01 keeps 5/6 turns and its share count. → **kept**.
- **(d) Why.** At 16k context the F16 KV cache is 1.75 GiB (112 KiB/token); K is half of it. q8_0 stores 32 values in
  34 bytes, so K shrinks from 0.875 to 0.46 GiB at full size. The measured RSS saving (0.41 GiB) matches that, which is
  consistent with the whole 16k cache buffer being resident from the start (`llama_kv_cache::clear` zeroes it;
  not checked separately). Speed barely changes: decode reads the K
  rows through `ggml_mul_mat` with a q8_0 source, which costs a dequantize per block but reads half the bytes, and at
  these context lengths (≤ 9k) the cache is a small part of the bytes read per token (weights: 1.9 GiB). The
  memory saved is what would let a longer context or a larger model fit; it is not needed at 16k today.

### Full test split on the Pi (S8 config, Night 2)
The S0 baseline finished only 5 of the 15 test tasks on the Pi (about 18 h of wall time); the rest were measured
on the host. With the S8 stack the whole frozen test split (11 BFCL + 4 custom) ran on the Pi in 1.5 h
(`results/runs/s8-full-test_n2`, same `pi/run_one.sh` settings, `--split test`):

{{FULL_PI}}

The Pi run matches the S5b host run (Arc GPU) task for task: 45/71 turns, 5/15 sessions, the same correct turns
on every task, one overflow (task 120) in both. The q8_0 K cache, 3 threads and CPU kernels therefore change no
scored outcome on the full split either. On the 5 tasks the baseline finished: wall 66,017 → 1,412 s (47× less),
energy 402 → 9.5 kJ, turns 7/17 → 9/17, overflows 3 → 1.

### S9: LoRA distillation from Qwen3-8B (host test split). **Discarded.**
- **(a) Motivation.** On the dev split with the S5b client, Qwen3-8B Q8_0 got 86/122 turns and 10/26 sessions,
  against 45/122 and 2/26 for the 1.7B (dev table above). Most 1.7B failures are wrong routes (wrong or missing
  calls), not invalid calls (validity is already ≥ 99%), so a better policy is what is missing, and the 8B has it.
  Spec task 6 lists LoRA distillation from Qwen3-8B traces as the leading candidate.
- **(b) Change.** Teacher traces: the 8B dev run above (dev split only; the test split was never shown to training).
  Turn-level rejection sampling: only model outputs from turns the BFCL checker (or the custom check) scored
  correct are trained on. `distill/build_dataset.py` rebuilds each teacher session through the 1.7B chat template
  exactly as the harness sends it (append-only splicing, compacted outputs), one session = one training sequence,
  loss only on the teacher's outputs + `<|im_end|>` (24 sessions, 200 targets: 115 calls, 85 answers; 147,826
  tokens, 18,698 of them targets; 0 token-count mismatches against llama-server). `distill/train_lora.py`: base
  `Qwen/Qwen3-1.7B` @ 70d244cc, LoRA rank 16, alpha 32, dropout 0.05 on q/k/v/o/gate/up/down, lr 1e-4 cosine, 2
  epochs, grad-accum 4 (12 optimizer steps), seed 624, bf16 on the laptop's Arc 140T GPU (PyTorch XPU), chunked
  causal attention to stay under the XPU's 4 GiB single-allocation limit. 3,686 s, peak 9.24 GiB; training loss
  0.55 → 0.21. `distill/merge_to_gguf.py`: merge, write `lm_head` back (tied embeddings; keeps the base GGUF's 311
  tensors), `convert_hf_to_gguf.py --outtype f16`, `llama-quantize Q8_0` →
  `models/Qwen3-1.7B-lora-r16-Q8_0.gguf` (2,165,039,008 B, same chat template). Keep rule, written before the eval
  (`results/overnight_preregistration.md`): host test turns > 45/71, sessions ≥ 5/15, validity ≥ 99%; only then
  the Pi.
- **(c) Delta (host test split, Arc GPU, same client as S5b):**

{{HOST_CHANGES:S5b>S9}}

  Totals: turns 45/71 → **39/71**, sessions 5/15 → **3/15**, validity 96/96 → 160/160, overflows 1 → 4, wall
  1,554 → 1,937 s. Tasks 130 and 142 (both solved by S5b) and custom 01 now overflow. On dev (in-sample: 24 of its
  26 sessions are training data) the student goes 45 → 59/122 turns and 2 → 4/26 sessions, still far from the
  teacher's 86/122. → **discarded by the rule**; no Pi run.
- **(d) Why.** The extra calls are loops: the student repeats an identical read-only call (same tool, same
  arguments) step after step: 78 repeats on test (S5b: 6; the teacher on dev: 0), mostly `get_watchlist` (37),
  `get_order_details` (22) and `get_stock_info` (19), until the 20-step limit (3 turns) or the 16k context runs out
  (all 4 overflowing tasks contain such loops: 120, 130, 142, custom 01). The teacher often checks state after acting (33 of its dev steps are `get_order_details`)
  but then stops. Hypothesis, not tested: with 200 targets the student learned "check again after a tool result"
  without the 8B's ability to see that the check already answered the question; the training loss of 0.21 on so
  little data also points to memorizing the 24 sessions. What could be tested next: fewer steps (1 epoch or lower
  lr), adding the base model's own correct turns, or a client-side guard that refuses an identical repeated call.

### S9b: the same LoRA with 1 epoch (one pre-registered retry). **Discarded.**
- **(a) Motivation.** S9's failure was repeated identical calls, with training loss 0.21 after 2 epochs on 200
  targets: a sign of over-training. Written before training (`results/overnight_preregistration.md`): one retry
  only, changing only the training length, with the same keep rule as S9.
- **(b) Change.** `distill/run_s9b.sh`: `train_lora.py --epochs 1` (6 optimizer steps, 3,368 s, peak 9.24 GiB, last
  loss 0.25), then the same merge (`models/Qwen3-1.7B-lora-r16-e1-Q8_0.gguf`) and the same host test run.
- **(c) Delta (host test split):**

{{HOST_CHANGES:S5b>S9b}}

  Turns 45/71 → **40/71**, sessions 5/15 → **4/15**, overflows 1 → **0**, validity 96/96 → 78/78, repeated
  identical calls 6 → **0** (S9: 78). → **discarded by the rule** (turns must exceed 45).
- **(d) Why.** The hypothesis holds: with half the training the loops are gone (0 repeats, no overflows; task
  120's overflow also disappears). The whole loss is one task: on task 130's first turn the student answers in
  prose ("I will place a buy order…") without calling `place_order`, so no order exists and the next four turns
  use a made-up order id (5/5 → 0/5). That is the opposite error to S9: S9 calls too often, S9b stops once too
  early. With 24 training sessions the student moves between these two failure modes rather than toward the
  teacher; on this split neither LoRA beats the base 1.7B. More teacher data (the 8B on more tasks than the 22 dev
  ones) would be the next thing to try, and cannot use the test tasks.

### S7: Q4_K_M weights, plain vs imatrix (on top of S8). **Discarded.**
- **(a) Motivation.** Decode is bandwidth-bound: every generated token reads all 2.17 GB of Q8_0 weights plus
  the KV cache. Q4_K_M (5.03 bits per weight) reads 1.28 GB, 1.69× less. Spec task 5 also asks for an importance
  matrix computed on our own traces vs generic text.
- **(b) Change.** Three files from the same `models/Qwen3-1.7B-F16.gguf` (llama.cpp b12032):
  `llama-quantize [--imatrix quant/imatrix-base-{own,generic}.gguf] models/Qwen3-1.7B-F16.gguf <out> Q4_K_M`
  (1,282,439,552 B plain; 1,282,439,776 B with an imatrix; same tensor types: Q4_K, Q6_K for some
  `ffn_down`/`attn_v`, F32 norms). imatrices: `llama-imatrix -c 512 --chunks 256` over 336k tokens each;
  "own" = the 26 dev-split prompt chains of the teacher and student runs (`quant/make_calib.py`; no test task),
  final perplexity 3.32; "generic" = wikitext-2 train, perplexity 17.66. Host test with the S5b client; Pi run of
  the plain file on the 7 tasks with the S8 server settings (`-fa off -ctk q8_0`, 3 threads). Rule, written
  before the results: choose among the three by host test turns, keep if at most 2 turns and 1 session below the
  parent and faster on the Pi.
- **(c) Delta.** Host test split (parent S8 = S5b on the host):

  | File | Turns | Sessions | Validity | Overflows | Repeated identical calls |
  |---|---|---|---|---|---|
  | Q8_0 (S8/S5b) | 45/71 | 5/15 | 96/96 | 1 | 6 |
  | Q4_K_M plain | 37/71 | 3/15 | 277/279 | 3 | 48 |
  | Q4_K_M imatrix own traces | **39/71** | **5/15** | 225/226 | 3 | 17 |
  | Q4_K_M imatrix wikitext | 39/71 | 3/15 | 206/206 | 3 | 33 |

  The imatrix on our own traces is the chosen variant (turns tied with wikitext, more sessions), but it is still
  6 turns below Q8_0 → **discarded by the rule**. Per task, own-trace imatrix vs Q8_0:

{{HOST_CHANGES:S5b>S7-imat-own}}

  Pi, plain file, every metric on the 5 Pi tasks:

{{DELTA:S7}}

  On all 7 tasks: turns 22/31 → 10/31, sessions 3/7 → 1/7, steps 75 → 278, wall 2,500 → 4,797 s, energy 16.4 →
  31.4 kJ, peak RSS 5.55 → **4.18 GiB**. The Pi and the host give the same per-turn results on all 7 tasks, so
  the loss is the weights, not ARM kernels. Speed at the same context depth (all Pi steps, by prompt size):

  | Prompt tokens | 2–4k | 4–6k | 6–8k | 8–10k | 10–12k | ≥12k |
  |---|---|---|---|---|---|---|
  | Decode tok/s Q8_0 → Q4_K_M | 4.86 → 6.71 (+38%) | 4.27 → 5.81 (+36%) | 3.81 → 4.84 (+27%) | 3.55 → 4.48 (+26%) | 3.23 → 3.97 (+23%) | 2.78 → 3.46 (+24%) |
  | Prefill tok/s (steps ≥ 64 new tokens) | 34.2 → 28.1 (−18%) | 25.7 → 22.4 (−13%) | 18.8 → 17.9 | 16.4 → 15.8 | 14.6 → 13.3 | 12.3 → 11.3 |

- **(d) Why.** Quality: at 4 bits the 1.7B loses the stop decision more often: repeated identical read-only calls
  go from 6 to 48 (plain), and the extra steps fill the context (3 overflows instead of 1). The own-trace imatrix
  protects the weights that matter on our prompts best (17 repeats, all 5 sessions kept), wikitext less (33), so
  calibration on own traces helps, but not enough. Speed: decode gains 24–38%, not the 1.69× of the byte count,
  because Q4_K must unpack 4-bit values and 6-bit scales before the dot product, and on the A76 (dotprod, no
  i8mm) that compute is not hidden behind memory reads; the gain shrinks with depth as the (unchanged) KV cache
  becomes a larger part of the bytes read. Prefill is compute-bound, so the extra unpacking makes it slower, up
  to 18%. Net: the format would be about 25% faster per token and save 1.4 GiB, but the agent takes 3.7× as many
  steps, so every task metric and the wall time get worse. The memory saving would only matter for a larger
  model or a longer context (optional size-selection experiment).

### S10: Cap final answers at 48 tokens (client, on top of S8). **Kept.**
- **(a) Motivation.** On the S8 full test split on the Pi, final-answer steps (prose after the tool results) are
  2,581 s of decode, 49% of the 5,288 s wall time, and 81% of the generated tokens (10,969 of 13,589; median
  answer 128 tokens, p90 391). BFCL scores the calls and the custom checks read backend state, so this prose is
  never scored; it only matters as history for later turns. All 88 call outputs in that run start with
  `<tool_call>`, so a step's first tokens tell a call from an answer.
- **(b) Change.** `harness/run.py --answer-cap 48` (`complete_step`): each step asks llama-server for 48 tokens.
  A tool call cut at 48 is continued in a second request (prompt + output, cached, up to the normal 512); prose
  ends at 48 and goes into the history as it is. 48 was chosen from the S8 run (5 of its 88 calls are longer);
  one value, no tuning on test. Server and model as S8. Pi: `pi/run_one.sh s10-cap48_n2 … --answer-cap 48`.
  Keep rule written before the runs (`results/overnight_preregistration.md`).
- **(c) Delta.** Host test split: identical per-turn results to S5b/S8 on all 15 tasks (45/71 turns, 5/15
  sessions, custom 01 5/6); host wall 1,554 → 755 s. Pi, every metric on the 5 Pi tasks:

{{DELTA:S10}}

  On all 7 tasks: turns 22/31 → 22/31, sessions 3/7 → 3/7, wall 2,500 → **1,915 s (−23%)**, energy 16.4 →
  **12.8 kJ (−22%)**, generated tokens 5,241 → 2,922, decode 1,219 → 638 s; prefill unchanged (1,268 → 1,254 s).
  17 of 27 answers hit the cap; 1 call needed a continuation. On the 5 BFCL Pi tasks alone the gain is only
  −2% (1,412 → 1,380 s), because task 113's new loop (below) costs about as much as the shorter answers save
  there; the gain comes from tasks with many answer steps (custom 01, 03, task 130). → **kept** (rule: 7-task
  wall time).
- **(d) Why.** Decode costs 0.2–0.4 s per token on the Pi whatever the token is for, so cutting the tokens that are
  never scored cuts wall time almost one for one: custom 03 669 → 318 s, custom 01 419 → 217 s. The saving is
  smaller than the estimate from S8 (which assumed unchanged routes) because one task changes route: task 113
  (0/2 in both) goes from 6 to 23 steps after a capped answer: in turn 1 it repeats `get_stock_info` until the
  20-step limit (wall 93 → 167 s). Shorter answers also mean less history to prefill, but answers are a small
  part of the context next to tool outputs, so prefill is unchanged. Risk: a later turn that needs a detail the
  model only wrote in its answer. No scored turn changed on the 15 test tasks (custom 01, the early-detail task
  on the Pi, keeps 5/6), but that is evidence on these tasks only.

### S11: Prompt-lookup speculative decoding (on top of S10). **Kept.**
- **(a) Motivation.** After S10 most decoded tokens are tool calls, whose JSON scaffold, tool names and arguments
  (symbols, order ids, user ids) already appear earlier in the context. Decode runs at 3–5 tok/s on the Pi, while a
  small batch prefills at about 25 tok/s with flash attention off (S4b), so checking a few guessed tokens in one
  batch can cost less than decoding them one at a time.
- **(b) Change.** llama-server `--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8`
  (match the last 3 tokens in the context, propose up to 8 following tokens; usual prompt-lookup values, not
  tuned). Greedy decoding, so the output should not change. Rule written before the runs
  (`results/overnight_preregistration.md`).
- **(c) Delta.** Host test split: same per-turn results as S10 on all 15 tasks; 169 of 172 outputs are
  byte-identical (the other 3 differ through batch-size numerics, with the same calls). Pi, every metric on the 5
  Pi tasks:

{{DELTA:S11}}

  On all 7 tasks: turns 22/31 → 22/31, sessions 3/7 → 3/7, wall 1,915 → **1,710 s (−11%)**, energy 12.8 →
  **11.7 kJ**, decode 638 → 461 s, peak RSS unchanged. 1,001 of 3,223 drafted tokens accepted (31%). Part of the
  wall gain is task 113 not entering its S10 loop (23 → 6 steps, 167 → 57 s), a route change caused by
  numerics, not by the method. On the 6 tasks with the same route: wall 1,749 → 1,654 s (−5%), decode 520 →
  425 s (−18%). Decode speed at the same context depth (tok/s, all Pi steps):

  | Prompt tokens | 2–4k | 4–6k | 6–8k | 8–10k | 10–12k | ≥12k |
  |---|---|---|---|---|---|---|
  | S10 → S11 | 4.94 → 5.60 | 4.47 → 5.38 | 3.87 → 5.55 | 3.67 → 6.90 | 3.15 → 5.90 | 2.81 → 4.92 |

- **(d) Why.** Decode is bandwidth-bound: each step reads all weights and the KV cache to produce one token.
  Checking k drafted tokens reads them once for k+1 positions, so every accepted token saves almost a full read
  of the weights. The gain grows with depth (+13% at 2–4k, up to +88% at 8–10k) because deeper steps are the
  slowest per token, and at depth the calls copy more from the context (ids and symbols from long tool outputs).
  Wrong drafts cost only the extra positions in the batch, which are cheap next to a full weight read. Prefill is
  unchanged (1,254 → 1,227 s), so prefill of tool outputs is now 72% of the wall time.

### Final stack on the full test split (S11, Pi)
Kept chain: S0 → S1 (F16) → S2 (prompt cache) → S3 (Q8_0) → S2a (append-only prompts) → S4 (3 threads) → S4b
(flash attention off) → S5a/S5b (tool-output compaction, list cap 32) → S8 (q8_0 K cache) → S10 (answer cap 48)
→ S11 (n-gram speculative decoding). Run `results/runs/final-s11-full-test_n2`: all 15 frozen test tasks,
`pi/run_one.sh final-s11-full-test_n2 models/Qwen3-1.7B-Q8_0.gguf "--cache-ram 0 -fa off -ctk q8_0 --spec-type
ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8" test --compact-outputs --compact-lists 32
--answer-cap 48` (table "Full test split on the Pi" above).

- Accuracy: 45/71 turns, 5/15 sessions, 95/95 valid calls, 1 overflow, the same on every task as S8 and as the
  host run of S11. Baseline on the host: 27/71 turns, 1/15 sessions, 10 overflows.
- Full split vs S8: wall 5,288 → **3,025 s (−43%)**, energy 34.2 → **20.5 kJ (−40%)**, decode 3,161 → 1,060 s,
  generated tokens 13,589 → 5,566, prefill 2,104 → 1,931 s, peak RSS 5.55 → 5.56 GiB, Tmax 70.0 °C, 0x0.
- Against the baseline on the 5 tasks it finished on the Pi: wall 66,017 → 1,214 s (54× less), energy 402 →
  8.4 kJ (48× less), turns 7/17 → 9/17, sessions 1/5 → 2/5.
- Time to first call: cold (process start, model load from USB storage, first prefill) 90.3 s; warm, first task
  of the run (system prompt not cached) 83.2 s; warm, later tasks (system prompt cached) 6–8 s.
- What remains: prefill of new tool-output tokens is 64% of the wall time (1,931 of 3,025 s).

## Harness improvements (client-side category, on top of S11)
These steps change only what our client sends to the model (`harness/outfilter.py`, flags of `harness/run.py`).
Weights, llama-server build and server flags stay at S11. Full candidate list with motivation:
`results/harness_improvements.md`; keep rules written before each run: `results/overnight_preregistration.md`
(section "Harness category"). Order: dev split (laptop) → frozen test split (laptop) → Pi.

**Motivation (S11, Pi, full test split).** `get_order_details` in long-context mode returns 8 filler prose
paragraphs (company overview, risks, outlook, ...), ~1,594 tokens per call; it is the only tool with long prose.
1,492 of 1,931 s of prefill is in the steps right after such outputs. Task 120 repeats the call 7 times, overflows,
and takes 811 s (27% of the run). No task question asks about that prose, and BFCL never scores it.

**Dev split (laptop, 26 tasks):**

{{HARNESS_DEV}}

**Test split (laptop, 15 tasks):**

{{HARNESS_TEST}}

**Pi, 7-task set (101, 111, 113, 120, 130, custom 01, 03):**

{{HARNESS_PI}}

### H1 + H2: repeated-text dedup + repeated-call stub. **Discarded (dev).**
(a) Task 120 loops on one call; 7 of 20 order-detail outputs repeat text already shown. (b) `--dedup-calls`: an
identical call with an identical result is shown as one line ("same result as step N, nothing has changed since");
`--dedup-text`: a string > 200 characters already shown in the task (ticker-like words masked) becomes a one-line
reference. (c) Dev: overflows 4 → 0, laptop wall −15%, but turns 43 → 41 (rule allowed −1). (d) All of the loss is
task 126. Under S11 its turn 1 loops on read-only calls to the step limit; nothing changes state, so BFCL scores
the turn correct. The stub ends that loop, and the model then makes state-changing calls nobody asked for
(`fund_account`, `withdraw_funds`): turn wrong. Later turns loop anyway by alternating two reads, each a repeat.
Lesson: a shorter result does not stop a loop (the model repeats a sequence), and on this benchmark breaking a
read-only loop can be worse than letting it run. The H1+H2+H3 dev run was stopped once its parent was discarded.

### H3: long-prose cap at 160 characters. **Kept.**
(a) The filler paragraphs above. (b) `--cap-strings 160`: any string in a tool output longer than 160 characters
is cut at the last word boundary, followed by `[... N more characters omitted]`. Generic (no tool or task rule);
the value was fixed before any run so that the first sentence of each paragraph survives. Applied after S5a/S5b
compaction; only new tool messages change, so the cached prefix stays valid. (c) Dev 43 → 44 turns, overflows
4 → 1; test 45/71, 5/15, same turns on every task as S11, overflows 1 → 0; Pi 7 tasks: wall 1,710 → 928 s
(−46%), prefill 1,227 → 397 s (−68%), energy 11.7 → 6.2 kJ, prompt tokens processed 25,009 → 11,375, peak RSS
5.56 → 5.04 GiB, same turns on every task. (d) Each order-details output falls from ~1,600 to ~300 tokens; Pi
prefill at these depths is ~20 tok/s, so each call saves about a minute and every later step attends over a
shorter context. Task 120 no longer overflows (it still loops on reads, 0/3) and drops from ~800 to 242 s on the
Pi. Decode rises slightly (461 → 507 s) from more, cheaper steps (75 → 95).

### H1 on top of H3: repeated-text dedup. **Kept (marginal).**
(a) H1 alone passed dev (44/122) once separated from the stub. (b) `--dedup-text` as above, now after the H3 cap
(it dedups the capped paragraphs too; mostly the same template text for another symbol). (c) Dev 44 → 44; test
45/71, 5/15, same turns on every task as H3; Pi 7 tasks: wall 928 → 919 s (−1%), prompt tokens processed −3%,
energy 6.2 → 6.1 kJ. (d) H3 already removed most of the repeated text, so little is left to dedup. The gain is
within run-to-run noise; it is kept because the pre-registered rule is met and it never changed a score, but it
should not be presented as a measurable speed-up.

### H6: system-prompt KV snapshot. **Kept.**
(a) The first call of a session waits for the prefill of the system prompt: 30 tool schemas, 3,006 tokens, about
77 s on the Pi (warm time to first call 82.8 s, cold 90.3 s). The prompt is the same for every task, so this is
pure repeated work whenever the server's slot does not already hold it: a cold start, a restart, a slot used for
another prompt (`--cache-ram 0` keeps no copy), or every task under `--cold-task-start`.
(b) `--slot-snapshot` (`SlotSnapshot` in `harness/run.py`): the server gets `--slot-save-path cache/slots`. Once,
the client prefills the prompt up to the first user message and saves slot 0 (`POST /slots/0?action=save`). At
the start of every task it restores that file (`?action=restore`), so the first request only prefills the user
turn. The file name hashes the prefix, model, build and server args, so a changed template, tool set, model or KV
type never restores a stale cache. The file is 264 MB on the Pi (q8_0 K, f16 V). Every task starts from the same
state, so the first request keeps the prompt cache on even with `--cold-task-start`.
(c) Host test split: 45/71, 5/15, 160/160 valid, the same per-turn result on 15/15 tasks as H3 + H1 and the same
generated tokens on 15/15; first requests 18–61 instead of ~3,050 prompt tokens. Pi, 7-task set (warm server,
`pi/run_one.sh`): same turns on 7/7 tasks; first task: warm first call 83.8 → 7.1 s, wall 136 → 59 s. The 7-task
wall rises 919 → 1,258 s, all from task 120 (35 → 60 steps, 0 turns either way; see (d)). Paired Pi check, 4
tasks outside the 7-task set (135, 142, custom 02, 04), both with `--cold-task-start`: same turns on 4/4, wall
827 → 529 s (−36%), prefill 484 → 178 s, decode unchanged (336 → 341 s), energy 5.6 → 3.5 kJ (−38%), peak RSS
5.01 GiB both. Cold start (process start → first call) 90–92 → 11–16 s.
(d) Restoring 3,006 tokens of KV takes ~0.1 s; prefilling them takes ~77 s at ~40 tok/s. On a warm server running
tasks back to back the slot already holds the prompt after the first task (prompt caching, S2), so H6 saves time
only on the first task there. It also removes a task-order dependence: without it a task on a warm Pi server
started from whatever the previous task left in the slot, and task 120 took a different route on the Pi than on
the host (`withdraw_funds` at step 10). With H6 the Pi takes exactly the host's route on 120 (same calls, 1,433 vs
1,424 tokens), including a costly `get_transaction_history` step, which is the whole 7-task wall increase.
Caveat: the cold-start numbers had the model and snapshot in the page cache (restore at ~2.6 GB/s, faster than the
USB drive); from storage, add ~12 s for the model and ~1.4 s for the snapshot (~25 s total). Measuring that needs
`drop_caches` (sudo).

**Pi, H6 paired check (4 tasks, both runs with `--cold-task-start`):**

{{HARNESS_PI_PAIRED}}

**Time to first call (Pi):**

{{FIRST_CALL}}

### H10: answer cap continues a call that follows prose. **Kept (fix, no score change).**
(a) S10 asks for 48 tokens and continues the output only if it *starts* with `<tool_call>` (true for 88 of 88 call
outputs when S10 was designed). When the model writes prose first ("I apologize… let me try again.") and then a
call, the call is cut at 48 tokens, fails validation as an unclosed `<tool_call>`, and the model repeats the same
prose and cut call until the step limit. Dev split (H3 + H1): 38 such steps, all in task 131; test split: 0. Found
in a demo rehearsal (demo_03, 19 in one turn); the decision uses dev/test/Pi only, never the demo tasks.
(b) `--cap-continue-anywhere`: continue a capped output if `<tool_call>` appears anywhere in it. Prose without a
call is still cut at 48 tokens. Prompts are unchanged.
(c) Dev: unclosed-call steps 38 → 0, validity 377/436 = 86.5% → 396/417 = 95.0%, steps 521 → 503, turns 44/122
and sessions 2/26 unchanged (only task 131's output changed: 69 → 51 steps, valid calls 26/65 → 45/46). Test:
identical on 15/15 tasks (same turns and tokens). Pi 7 tasks: identical on 7/7, wall +0.15%, energy −0.2%.
(d) The fix only matters when prose precedes a call, which the test split never does. It makes the call complete
and valid, but it cannot make a wrong action right: in 131 the completed calls are still the wrong ones, so the
turns stay wrong. It is kept because it removes invalid calls at no measured cost, not as an accuracy gain. It
also shows that call validity and task success move separately (the spec asks to report them separately).

### Live demo (Task 8)
`harness/demo.py` runs one session on the Pi with the final stack (S11 + H3 + H1 + H6 + H10) and prints every step:
calls and validity, raw vs shown tool-output size, prefill / decode / tool time per step and per turn, and at the
end the functional check, time to first call, energy, peak RSS and `get_throttled`. The demo tasks
(`tasks/demo_tasks.jsonl`, 3 tasks) were written after the final stack was frozen and are in neither split; they
are not used for tuning. Pi rehearsal of demo_01 (`results/runs/demo-demo_01_20261219_223109`): 4/6 turns,
session failed (a message sent to `receiver_id='bob'` without `get_user_id`), cold start 11.4 s, wall 98 s
(prefill 24 s, decode 74 s), 633 J, 4.88 GiB, 0x0. The laptop rehearsals of all three demo tasks failed (4/6, 4/6,
3/6), in line with 5/15 on the test split; details in `docs/demo.md`. The demo_03 rehearsal exposed a generic S10
weakness (prose before a call gets the call cut at the cap; 38 such steps on the dev split), listed as H10.

### Final harness stack on the full test split (S11 + H3 + H1, Pi)
Run `results/runs/final-h13-full-test_n3`: the S11 command plus `--cap-strings 160 --dedup-text`, all 15 frozen
test tasks on the Pi.

- Accuracy: 45/71 turns, 5/15 sessions, 113/113 valid calls, **0 overflows** (S11: 1, task 120). Same turns
  correct on every task as S11 on the Pi and as the H3+H1 host run.
- Full split vs S11: wall 3,025 → **1,823 s (−40%)**, energy 20.5 → **12.0 kJ (−41%)**, prefill 1,931 → 689 s,
  prompt tokens processed 42,792 → 19,263, decode 1,060 → 1,084 s (more, cheaper steps: 154 → 174), peak RSS
  5.56 → 5.02 GiB, Tmax 70.5 °C, 0x0.
- Against the baseline on the 5 tasks it finished on the Pi: wall 66,017 → 591 s (112× less), energy 402 →
  3.9 kJ (103× less), turns 7/17 → 9/17, sessions 1/5 → 2/5, overflows 3 → 0.
- Time to first call is unchanged (cold 89.8 s; warm first task 82.8 s; later tasks 6–8 s): the system prompt is
  the same. H6 (above) addresses this: cold start 11–16 s, warm first task 7 s.
- Where the time now goes: decode 1,084 s (59%), prefill 689 s (38%). The next harness candidates (H4–H9 in
  `results/harness_improvements.md`) target accuracy (empty turns, early details) and time to first call (H6).

### Final stack on the full test split (S11 + H3 + H1 + H6 + H10, Pi)
Run `results/runs/final-h10-full-test_n4` (2026-12-20): the S11 + H3 + H1 command plus `--slot-snapshot
--cap-continue-anywhere`, all 15 frozen test tasks, `pi/run_one.sh`.

- Accuracy: 45/71 turns, 5/15 sessions, 144/144 valid calls, 0 overflows. The per-turn result is the same on every
  task as the previous full-split run (`final-h13-full-test_n3`) and as the host twin (`h10-test-host_20261220_005702`).
- Time to first call: cold 13.8 s (was 89.8 s; model and snapshot page-cached), warm first task 7.2 s (was 82.8 s).
- Wall 1,823 → **2,225 s (+22%)**, energy 12.0 → 14.7 kJ, prefill 689 → 988 s, decode 1,084 → 1,166 s,
  steps 174 → 201, peak RSS 5.02 → 5.41 GiB (task 120's 12.6k-token context), 0x0.
- All of the increase is two route changes on tasks whose score does not change:
  - 120: 35 → 60 steps, 230 → 670 s, 0 turns both. It now takes the host's route, which includes a
    `get_transaction_history` step.
  - 123: 8 → 10 steps, 79 → 100 s, same turns. The host twin takes 8 steps, so this one moved *away* from the host.
- Without 120 and 123: wall 1,514 → 1,456 s (−4%), energy 10.0 → 9.5 kJ (H6 on the first task: 134 → 59 s).
- Reading: H6 and H10 change no score and no prompt text, but they change the numerical state at a task's start (the
  system prompt's KV now comes from one restored batch instead of the previous task's cache). At temperature 0 a
  tiny numerical difference can flip one token and send a task down a different route. Task 113 shows the same
  effect between Pi and host in every run since S3. Route-level wall time on 2 of 15 tasks is therefore noise
  of about ±400 s on this split. Per-task speed gains must be read on tasks with the same route, and the headline
  speed claim against the baseline must name the run: on the baseline's 5 Pi tasks (101, 111, 113, 120, 130) the
  final stack takes 953 s and 6.4 kJ, **69× less wall time and 63× less energy** than the baseline (66,017 s,
  402 kJ). The previous full-split run had 591 s (112×) on the same 5 tasks; the difference is task 120's route.
  Both runs score the same turns.

## Pareto plots

`results/plots/pareto_energy.png` and `results/plots/pareto_wall.png` (generated by `py -3 analysis/pareto.py`, data
in `results/plots/pareto_points.csv`). One point per step: x = Pi energy or wall time on the 5 Pi tasks (101, 111,
113, 120, 130), y = turn accuracy on the 15-task test split (laptop, same weights and client). Steps S0–S4b move
only left (cost), S5a and S5b move up (accuracy), S10 to H1 move left again; S7 (Q4_K_M) is the only step worse on
both axes. The Pareto-optimal point is H3/H1: 3.95 kJ and 593 s at 45/71. H6 and H10 have the same score and sit
to its right only because task 120 took a longer route on the Pi. Energy per correct turn on the 5 Pi tasks:
57.5 kJ (S0, 7 correct turns) → 0.70 kJ (final stack, 9 correct turns), 82× less.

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
5. **Cold start (done: H6, kept):** {{v:S2.warm_first}} s of warm time to first call (first task of a run) is mostly prefilling the
   shared system prompt (≥{{v:sys_prompt_tok}} tokens); try saving and restoring
   that cache slot (`--slot-save-path`).
6. **Bandwidth reference:** STREAM (Milestone 1 build) reports 8.5 GB/s, below the ~{{v:mb.q8_bw}} GB/s that decode
   achieves, so that STREAM number is too low. Night 0 re-runs it with `-O3 -march=native -fopenmp`.
