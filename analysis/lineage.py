#!/usr/bin/env python3
"""Regenerate results/lineage.md from the run logs.

    py -3 analysis/lineage.py            # writes results/lineage.md
    py -3 analysis/lineage.py --stdout   # prints it instead

The prose lives in analysis/lineage_template.md. Every number in the output comes from this script:
  {{TABLE_NAME}}        a generated table (see TABLES below)
  {{TABLE_NAME:arg}}    a generated table with an argument (usually a step id)
  {{v:key}}             a single computed value (see values())
Do not edit numbers in results/lineage.md by hand; change the template or this script and re-run.

Sources
  Pi runs   results/runs/<dir>/{sessions,steps}.jsonl  (latency, energy, memory, thermals; 5 test tasks)
  Host runs results/runs/<dir>/...                     (accuracy on the full 15-task test split)
  Benches   results/bench/<tag>_<ts>/bench_*.jsonl, energy.jsonl, manifest.json   (llama-bench on the Pi)
  Memory    results/memory_breakdown_<fmt>.log                                     (llama-server -lv 4)

To add a lineage step: append to STEPS (and to SPOT_PAIRS if it has a Pi run and a host twin).
"""
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
BENCH = ROOT / "results" / "bench"
TEMPLATE = Path(__file__).resolve().parent / "lineage_template.md"
OUT = ROOT / "results" / "lineage.md"
PI_TASKS = ["101", "111", "113", "120", "130"]  # multi_turn_long_context_<id>

# id -> label, Pi run dirs (later dirs override earlier ones per task), host twin, parent step, status
STEPS = {
    "S0": dict(label="S0 baseline BF16, stateless",
               pi=["baseline-bf16_20261123_212743", "baseline-bf16-t130_20261127_003535"],
               host="baseline-bf16-host_20261122_012100", parent=None, status="baseline"),
    "S1": dict(label="S1 F16 weights, stateless", pi=["f16_p2"],
               host="f16-host_20261205_133749", parent="S0", status="kept"),
    "S2": dict(label="S2 S1 + prompt caching", pi=["f16-cache_p2"],
               host="f16-cache-host_p2", parent="S1", status="kept"),
    "S3": dict(label="S3 S2 with Q8_0 weights", pi=["q8-cache_p2"],
               host="q8-0-host_p2", parent="S2", status="kept (provisional)"),
    "S2a": dict(label="S2a S3 + append-only prompts", pi=["q8-cache-append_p2"],
                host="q8-cache-append-host_p2", parent="S3", status="kept"),
    # Not a lineage step: S2a applied directly to S2 (F16), to show the behaviour change is caused by the
    # prompt, not by Q8_0. Shown in the side tables only.
    "S2a-F16": dict(label="(ref) S2 + append-only prompts, F16", pi=["f16-cache-append_p2"],
                    host="f16-cache-append-host_p2", parent="S2", status="reference only"),
    # Night 1 (pi/night1.sh, 2026-12-16/17). S4 and S4b change only runtime settings, so they have no host run of
    # their own; their host twin is the S2a host run (threads and flash attention do not change the client).
    "S4": dict(label="S4 S2a with 3 threads", pi=["s4-t3_n1"],
               host="q8-cache-append-host_p2", parent="S2a", status="kept"),
    "S4b": dict(label="S4b S4 + flash attention off", pi=["s4b-fa0_n1"],
                host="q8-cache-append-host_p2", parent="S4", status="kept"),
    "S5a": dict(label="S5a S4b + numeric compaction", pi=["s5a_n1"],
                host="s5a-compact-test-host_20261216_145518", parent="S4b", status="kept"),
    "S5b": dict(label="S5b S5a + list cap 32", pi=["s5b32_n1"],
                host="s5b32-gpu-test-host_20261216_211102", parent="S5a", status="kept"),
    # Night 2 (pi/run_one.sh). S8 is a runtime setting (K-cache type): its host twin is the S5b host run.
    "S8": dict(label="S8 S5b + q8_0 K cache", pi=["s8-ctkq8_n2"],
               host="s5b32-gpu-test-host_20261216_211102", parent="S5b", status="kept"),
    # S7: Q4_K_M weights. Three files (plain, imatrix own traces, imatrix wikitext); all lose turns on the host
    # test split. The Pi run uses the plain file to measure the format's speed (an imatrix changes the values,
    # not the tensor types, so the kernels are the same).
    "S7": dict(label="S7 S8 with Q4_K_M weights (plain)", pi=["s7-q4km-plain_n2"],
               host="s7-q4km-plain-test-host_20261217_070319", parent="S8", status="discarded"),
    # S10: client-side answer cap (harness --answer-cap 48), on top of S8.
    "S10": dict(label="S10 S8 + answer cap 48 tokens", pi=["s10-cap48_n2"],
                host="s10-cap48-test-host_20261217_091921", parent="S8", status="kept"),
    # S11: prompt-lookup speculative decoding (llama-server ngram-simple), on top of S10.
    "S11": dict(label="S11 S10 + n-gram speculative decoding", pi=["s11-ngram_n2"],
                host="s11-ngram-test-host_20261217_093356", parent="S10", status="kept"),
}
LINEAGE = ["S0", "S1", "S2", "S3", "S2a", "S4", "S4b", "S5a", "S5b", "S8", "S7", "S10", "S11"]
# Steps whose Pi runs include the two custom test tasks (shown in PI_CUSTOM).
CUSTOM_STEPS = ["S5a", "S5b", "S8", "S7", "S10", "S11"]
# Night 1 S5a/S5b also ran two custom test tasks on the Pi (01 early detail, 03), shown in PI_CUSTOM.
PI_CUSTOM_TASKS = ["custom_long_context_01", "custom_long_context_03"]

# (step, Pi run dir, host run dir): every Pi run and its host twin, for the accuracy spot check.
SPOT_PAIRS = [
    ("S0", "baseline-bf16_20261123_212743", "baseline-bf16-host_20261122_012100"),
    ("S0", "baseline-bf16-t130_20261127_003535", "baseline-bf16-host_20261122_012100"),
    ("S1", "f16_p2", "f16-host_20261205_133749"),
    ("S2", "f16-cache_p2", "f16-cache-host_p2"),
    ("S3", "q8-cache_p2", "q8-0-host_p2"),
    ("S2a", "q8-cache-append_p2", "q8-cache-append-host_p2"),
    ("S2a-F16", "f16-cache-append_p2", "f16-cache-append-host_p2"),
    # Night 1. Host twins differ from the Pi config in runtime settings only (S4: 4 threads; S4b: flash attention
    # on; S5a: 4 threads, flash attention on; S5b: Arc GPU, cold task start), so these pairs also test that those
    # settings do not change the model's output.
    ("S4", "s4-t3_n1", "q8-cache-append-host_p2"),
    ("S4b", "s4b-fa0_n1", "q8-cache-append-host_p2"),
    ("S5a", "s5a_n1", "s5a-compact-test-host_20261216_145518"),
    ("S5b", "s5b32_n1", "s5b32-gpu-test-host_20261216_211102"),
    ("S8", "s8-ctkq8_n2", "s5b32-gpu-test-host_20261216_211102"),
    ("S8", "s8-full-test_n2", "s5b32-gpu-test-host_20261216_211102"),
    ("S7", "s7-q4km-plain_n2", "s7-q4km-plain-test-host_20261217_070319"),
    ("S10", "s10-cap48_n2", "s10-cap48-test-host_20261217_091921"),
    ("S11", "final-s11-full-test_n2", "s11-ngram-test-host_20261217_093356"),
    ("S11", "s11-ngram_n2", "s11-ngram-test-host_20261217_093356"),
    ("H3", "h3-cap160_n3", "h3-test-host_20261217_151236"),
    ("H3+H1", "h13-cap160-dedup_n3", "h13-test-host_20261217_155407"),
    ("H3+H1 full", "final-h13-full-test_n3", "h13-test-host_20261217_155407"),
    # H6 restores the same state at every task start, like the host's --cold-task-start.
    ("H6", "h6-snapshot_n4", "h6-test-host_20261219_210451"),
    ("H6 paired", "h6b-snapshot_n4", "h6-test-host_20261219_210451"),
    ("H6 paired control", "h6b-control_n4", "h13-test-host_20261217_155407"),
    ("H10", "h10-anywhere_n4", "h10-test-host_20261220_005702"),
    ("Final (H6+H10) full", "final-h10-full-test_n4", "h10-test-host_20261220_005702"),
]
HOST_TABLE = [
    ("BF16 stateless (S0)", "baseline-bf16-host_20261122_012100"),
    ("F16 stateless (S1)", "f16-host_20261205_133749"),
    ("F16 + cache (S2)", "f16-cache-host_p2"),
    ("Q8_0 stateless (S3 twin)", "q8-0-host_p2"),
    ("Q8_0 + cache + append (S2a)", "q8-cache-append-host_p2"),
    ("F16 + cache + append (ref)", "f16-cache-append-host_p2"),
    ("S2a + numeric compaction (S5a), CPU", "s5a-compact-test-host_20261216_145518"),
]
# Host-only steps (no Pi run yet): id -> host run dir. Used by HOST_CHANGES ("S2a>S5a").
HOST_ONLY = {"S5a": "s5a-compact-test-host_20261216_145518", "S5a-GPU": "s5a-gpu-test-host_20261216_194730",
             "S5b": "s5b32-gpu-test-host_20261216_211102",
             # S9: LoRA distilled from Qwen3-8B (distill/). Discarded on the host test split, so no Pi run.
             "S9": "s9-lora-r16-test-host_20261217_053430",
             # S9b: the one pre-registered retry of S9, 1 epoch instead of 2. Also discarded.
             "S9b": "s9b-lora-r16-e1-test-host_20261217_080435",
             "S7-imat-own": "s7-q4km-imat-own-test-host_20261217_080431",
             "S7-imat-generic": "s7-q4km-imat-generic-test-host_20261217_085136"}
# Dev split (design only): S5a on CPU (warm) vs S5b on GPU (cold). Mixed backend; see template.
DEV_TABLE = [("S5a dev, CPU, warm", "s5a-compact-dev-host_20261216_133524"),
             ("S5b dev (cap 32), Arc GPU, cold", "s5b32-gpu-dev-host_20261216_202817"),
             ("Teacher: Qwen3-8B Q8_0, S5b client, Arc GPU", "teacher-8b-q8-dev-host_20261217_020201"),
             ("S9 LoRA student (trained on 24 of these sessions)", "s9-lora-r16-dev-host_20261217_060652")]
# Full 15-task test split on the Pi. The S0 baseline only finished 5 test tasks (about 18 h); the S8 run is the first
# full test split on the Pi.
FULL_PI = [("S0 baseline (Pi, 5 tasks finished)", ["baseline-bf16_20261123_212743", "baseline-bf16-t130_20261127_003535"]),
           ("S8 (Pi, full test split)", ["s8-full-test_n2"]),
           ("Final stack S11 (Pi, full test split)", ["final-s11-full-test_n2"]),
           ("Final harness stack S11 + H3 + H1 (Pi, full test split)", ["final-h13-full-test_n3"]),
           ("Final stack S11 + H3 + H1 + H6 + H10 (Pi, full test split)", ["final-h10-full-test_n4"])]
# Harness category (client-side changes on top of S11; results/harness_improvements.md).
HARNESS_DEV = [("S11 reference", "s11-ref-dev-host_20261217_125705"),
               ("H1+H2: text dedup + repeated-call stub (discarded)", "h12-dev-host_20261217_133044"),
               ("H3: prose cap 160 (kept)", "h3-dev-host_20261217_140749"),
               ("H1 alone: text dedup", "h1-dev-host_20261217_143934"),
               ("H3 + H1 (kept, marginal)", "h13-dev-host_20261217_152450"),
               ("H10: answer cap continues prose-then-call (kept)", "h10-dev-host_20261220_005702")]
HARNESS_TEST = [("S11", "s11-ngram-test-host_20261217_093356"),
                ("H3: prose cap 160 (kept)", "h3-test-host_20261217_151236"),
                ("H3 + H1 (kept, marginal)", "h13-test-host_20261217_155407"),
                ("H6: system-prompt KV snapshot (kept)", "h6-test-host_20261219_210451"),
                ("H10: answer cap continues prose-then-call (kept)", "h10-test-host_20261220_005702")]
HARNESS_PI = [("S11", ["s11-ngram_n2"]), ("H3: prose cap 160 (kept)", ["h3-cap160_n3"]),
              ("H3 + H1 (kept, marginal)", ["h13-cap160-dedup_n3"]),
              ("H6: system-prompt KV snapshot (kept)", ["h6-snapshot_n4"]),
              ("H10: + answer cap continues prose-then-call (kept)", ["h10-anywhere_n4"])]
# H6 paired check on the Pi: 4 test tasks outside the 7-task set (135, 142, custom 02, 04), both runs with
# --cold-task-start so every task starts from the same state; only the snapshot differs.
HARNESS_PI_PAIRED = [("Control: S11 + H3 + H1, system prompt prefilled per task", ["h6b-control_n4"]),
                     ("H6: system prompt restored per task", ["h6b-snapshot_n4"])]
# Time to first call per run: (label, run dir).
FIRST_CALL = [("Parent S11 + H3 + H1, 7 tasks, warm server", "h13-cap160-dedup_n3"),
              ("H6, 7 tasks, warm server (snapshot built in this run)", "h6-snapshot_n4"),
              ("Control, 4 tasks, --cold-task-start", "h6b-control_n4"),
              ("H6, 4 tasks, --cold-task-start (snapshot restored from disk)", "h6b-snapshot_n4"),
              ("Demo CLI, demo_01 (snapshot restored from disk)", "demo-demo_01_20261219_223109")]
# S5a on the Arc GPU (Vulkan build of the same llama.cpp commit), cold task start. Added to the host table once
# all 15 tasks are in; compared with the CPU S5a run in GPU_VS_CPU.
GPU_S5A = "s5a-gpu-test-host_20261216_194730"
# S5a CPU re-run with --cold-task-start, stopped after 5 tasks (enough to compare with the warm CPU run).
COLD_S5A_PARTIAL = "s5a-cold-test-host_20261216_192356"
# Oracle prompt sizes on the test split (answer-key history, no generation): raw, S5a, S5b cap 32.
ORACLE_SIZES = [("Raw tool outputs", "oracle-bf16-host-sizes_20261124_115022"),
                ("S5a: numeric lists summarized", "oracle-s5a-host-sizes_20261216_133531"),
                ("S5b: + lists capped at 32", "oracle-s5b32-host-sizes_20261216_133541")]
KV_BENCH = ["kv-fa0-f16", "kv-fa1-f16", "kv-fa1-q8q8", "kv-fa1-q8q4", "kv-fa1-f16-32k", "kv-fa1-q8q8-32k"]
CACHE_RUNS = ["f16-cache_p2", "q8-cache_p2", "q8-cache-append_p2", "f16-cache-append_p2",
              "f16-cache-host_p2", "q8-cache-append-host_p2", "f16-cache-append-host_p2"]
MICROBENCH = [("BF16", "baseline-bf16_20261122_002017"), ("F16", "f16_20261205_154326"),
              ("Q8_0", "q8_0_20261205_155049")]
MEMORY_LOGS = [("BF16", "memory_breakdown_bf16.log"), ("F16", "memory_breakdown_F16.log"),
               ("Q8_0", "memory_breakdown_Q8_0.log")]
S4_SETTINGS = ["t1", "t2", "t3", "t4", "t3-pin123"]  # Night 0 tags: thr-<s> and thr-dec-<s>
S4_TOLERANCE = 0.05
S4_PREV, S4_CHOSEN = "t4", "t3"   # team decision 2026-12-16: depth-4096 rule (see template, S4)


# ----------------------------------------------------------------------------------------------- loading
def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def tkey(name):
    return name if name.startswith("custom") else name.rsplit("_", 1)[-1]


def sessions(dirs):
    """task -> session row; later dirs override earlier ones."""
    rows = {}
    for d in ([dirs] if isinstance(dirs, str) else dirs):
        for r in load(RUNS / d / "sessions.jsonl"):
            rows[tkey(r["task"])] = r
    return rows


def steps(dirs):
    """task -> ordered step rows of the attempt that produced the kept session row."""
    sess = sessions(dirs)
    keep = {(r["attempt"], t) for t, r in sess.items()}
    out = {}
    for d in ([dirs] if isinstance(dirs, str) else dirs):
        for s in load(RUNS / d / "steps.jsonl"):
            t = tkey(s["task"])
            if (s["attempt"], t) in keep:
                out.setdefault(t, []).append(s)
    return out


def pi_rows(step_id, tasks=PI_TASKS):
    rows = sessions(STEPS[step_id]["pi"])
    return [rows[t] for t in tasks if t in rows]


# ------------------------------------------------------------------------------------------- aggregation
def agg(rs):
    tot = lambda k: sum(r.get(k) or 0 for r in rs)
    en = [r.get("energy") or {} for r in rs]
    e_j = sum(e.get("energy_j", 0) for e in en)
    thr = {e.get("throttled_bits") for e in en} | {r.get("throttled") for r in rs}
    dec_s = tot("decode_ms") / 1e3
    return dict(
        n=len(rs), success=sum(bool(r["session_success"]) for r in rs),
        turns=tot("turns"), turn_ok=sum(sum(bool(x) for x in r["per_turn_correct"]) for r in rs),
        calls=tot("calls"), valid=tot("valid_calls"),
        overflows=sum(r.get("error") == "context_overflow" for r in rs), steps=tot("steps"),
        wall=tot("wall_s"), prefill=tot("prefill_ms") / 1e3, decode=dec_s, tool=tot("tool_ms") / 1e3,
        processed=tot("prompt_processed"), cached=tot("prompt_cached"), generated=tot("generated"),
        dec_tps=tot("generated") / dec_s if dec_s else 0.0,
        energy_kj=e_j / 1e3, mean_w=e_j / tot("wall_s") if tot("wall_s") else 0.0,
        peak_rss_gib=max((r.get("peak_rss_kb") or 0) for r in rs) / 1024 ** 2 if rs else 0.0,
        tmax=max((e.get("temp_max_c") or 0) for e in en) if rs else 0.0,
        throttled=",".join(sorted(t for t in thr if t)) or "n/a",
    )


def fmt_ratio(a, b):
    """'3.3x lower' style factor (a = before, b = after)."""
    if not a or not b:
        return "n/a"
    return f"{a / b:.1f}× lower" if b < a else f"{b / a:.2f}× higher"


def pct(a, b):
    return f"{(b - a) / a:+.0%}" if a else "n/a"


# ---------------------------------------------------------------------------------------------- tables
PI_COLS = [  # (header, key, format)
    ("Success", None, None), ("Turn acc", None, None), ("Validity", None, None), ("Overflows", "overflows", "{:d}"),
    ("Steps", "steps", "{:d}"), ("Wall s", "wall", "{:,.0f}"), ("Prefill s", "prefill", "{:,.0f}"),
    ("Decode s", "decode", "{:,.0f}"), ("Decode tok/s", "dec_tps", "{:.2f}"),
    ("Prompt tok processed", "processed", "{:,}"), ("Prompt tok cached", "cached", "{:,}"),
    ("Generated tok", "generated", "{:,}"), ("Energy kJ", "energy_kj", "{:.1f}"), ("Mean W", "mean_w", "{:.2f}"),
    ("Peak RSS GiB", "peak_rss_gib", "{:.2f}"), ("Tmax °C", "tmax", "{:.1f}"), ("Throttled", "throttled", "{}"),
]


def pi_cells(a):
    out = [f"{a['success']}/{a['n']}", f"{a['turn_ok']}/{a['turns']}", f"{a['valid']}/{a['calls']}"]
    out += [f.format(a[k]) for _, k, f in PI_COLS[3:]]
    return out


def t_pi_table(_=None):
    out = ["| Step | Status | " + " | ".join(h for h, _, _ in PI_COLS) + " |",
           "|" + "---|" * (len(PI_COLS) + 2)]
    for sid in LINEAGE:
        st = STEPS[sid]
        rows = sessions(st["pi"])
        missing = [t for t in PI_TASKS if t not in rows]
        a = agg(pi_rows(sid))
        out.append(f"| {st['label']}{' (missing ' + ','.join(missing) + ')' if missing else ''} | {st['status']} | "
                   + " | ".join(pi_cells(a)) + " |")
    return "\n".join(out)


def t_pi_custom(_=None):
    """S5a vs S5b on the Pi over all 7 Night-1 tasks (5 Pi tasks + 2 custom), plus the custom tasks per task."""
    out = ["| Step | Tasks | " + " | ".join(h for h, _, _ in PI_COLS) + " |", "|" + "---|" * (len(PI_COLS) + 2)]
    for sid in CUSTOM_STEPS:
        rows = sessions(STEPS[sid]["pi"])
        for name, ts in (("all 7", PI_TASKS + PI_CUSTOM_TASKS), ("custom 01 + 03", PI_CUSTOM_TASKS)):
            a = agg([rows[t] for t in ts if t in rows])
            out.append(f"| {STEPS[sid]['label']} | {name} | " + " | ".join(pi_cells(a)) + " |")
    out += ["", "| Custom task | Step | Per-turn correct | Session | Error | Peak context tok | Wall s | Energy kJ |",
            "|---|---|---|---|---|---|---|---|"]
    for t in PI_CUSTOM_TASKS:
        for sid in CUSTOM_STEPS:
            r = sessions(STEPS[sid]["pi"])[t]
            pt = "".join("✓" if x else "✗" for x in r["per_turn_correct"])
            out.append(f"| {t.replace('custom_long_context_', 'custom ')} | {sid} | {pt} "
                       f"({sum(map(bool, r['per_turn_correct']))}/{r['turns']}) | {'ok' if r['session_success'] else 'failed'} "
                       f"| {r['error'] or '—'} | {r['final_context_tokens']:,} | {r['wall_s']:,.0f} "
                       f"| {(r.get('energy') or {}).get('energy_j', 0) / 1e3:.1f} |")
    return "\n".join(out)


def t_delta(sid):
    """Every Pi metric, parent -> step, on the 5 Pi tasks."""
    par = STEPS[sid]["parent"]
    a, b = agg(pi_rows(par)), agg(pi_rows(sid))
    out = [f"| Metric (Pi, 5 tasks) | {par} | {sid} | Change |", "|---|---|---|---|"]
    for name, k in [("Session success", "success"), ("Per-turn correct", "turn_ok"), ("Valid calls", "valid"),
                    ("Context overflows", "overflows"), ("Steps", "steps")]:
        den = {"success": "n", "turn_ok": "turns", "valid": "calls"}.get(k)
        fa = f"{a[k]}/{a[den]}" if den else f"{a[k]}"
        fb = f"{b[k]}/{b[den]}" if den else f"{b[k]}"
        out.append(f"| {name} | {fa} | {fb} | {'same' if fa == fb else f'{b[k] - a[k]:+d}'} |")
    for name, k, f in [("Wall time s", "wall", "{:,.0f}"), ("Prefill time s", "prefill", "{:,.0f}"),
                       ("Decode time s", "decode", "{:,.0f}"), ("Prompt tokens processed", "processed", "{:,}"),
                       ("Prompt tokens cached", "cached", "{:,}"), ("Generated tokens", "generated", "{:,}"),
                       ("Decode tok/s (session avg)", "dec_tps", "{:.2f}"), ("Energy kJ", "energy_kj", "{:.2f}"),
                       ("Mean power W", "mean_w", "{:.2f}"), ("Peak RSS GiB", "peak_rss_gib", "{:.2f}"),
                       ("Tmax °C", "tmax", "{:.1f}")]:
        out.append(f"| {name} | {f.format(a[k])} | {f.format(b[k])} | {pct(a[k], b[k])} |")
    out.append(f"| get_throttled | {a['throttled']} | {b['throttled']} | |")
    return "\n".join(out)


def action(s):
    if s["calls"]:
        return "call " + "+".join(c["name"] for c in s["calls"])
    return f"answer ({s['generated']} tok{', hit cap' if s['stop_type'] == 'limit' else ''})"


def route(ss):
    return [(s["turn"], s["kind"], tuple(c["name"] for c in s["calls"])) for s in ss]


def divergence(sa, sb):
    """First step where the two trajectories take a different action, or None if routes are equal."""
    ra, rb = route(sa), route(sb)
    if ra == rb:
        return None
    i = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), min(len(ra), len(rb)))
    da = action(sa[i]) if i < len(sa) else "(session ended)"
    db = action(sb[i]) if i < len(sb) else "(session ended)"
    s = (sb if i < len(sb) else sa)[i]
    pa = sa[i]["prompt_tokens"] if i < len(sa) else None
    pb = sb[i]["prompt_tokens"] if i < len(sb) else None
    return dict(i=i, turn=s["turn"], step=s["step"], a=da, b=db, pa=pa, pb=pb)


def same_route_tasks(pa, pb):
    sa, sb = steps(STEPS[pa]["pi"]), steps(STEPS[pb]["pi"])
    return [t for t in PI_TASKS if route(sa[t]) == route(sb[t])]


def t_routes(sid):
    """Per-task comparison step vs parent on the Pi: which tasks changed route, where, and what it cost."""
    par = STEPS[sid]["parent"]
    ra, rb = sessions(STEPS[par]["pi"]), sessions(STEPS[sid]["pi"])
    sa, sb = steps(STEPS[par]["pi"]), steps(STEPS[sid]["pi"])
    out = [f"| Task | Route | First different step ({par} → {sid}) | Prompt tok at that step | Generated tok | "
           "Wall s | Energy kJ | Prompt tok processed | Decode tok/s |", "|" + "---|" * 9]
    groups = {"same": [], "changed": []}
    for t in PI_TASKS:
        a, b = ra[t], rb[t]
        dv = divergence(sa[t], sb[t])
        groups["same" if dv is None else "changed"].append(t)
        where = "—" if dv is None else f"turn {dv['turn']} step {dv['step']}: {dv['a']} → {dv['b']}"
        ptok = "—" if dv is None else f"{dv['pa']:,} → {dv['pb']:,}" if dv["pa"] and dv["pb"] else "—"
        ea, eb = (a.get("energy") or {}).get("energy_j", 0) / 1e3, (b.get("energy") or {}).get("energy_j", 0) / 1e3
        dta = a["generated"] / (a["decode_ms"] / 1e3)
        dtb = b["generated"] / (b["decode_ms"] / 1e3)
        out.append(f"| {t} | {'same' if dv is None else '**changed**'} | {where} | {ptok} "
                   f"| {a['generated']:,} → {b['generated']:,} | {a['wall_s']:,.0f} → {b['wall_s']:,.0f} "
                   f"| {ea:.2f} → {eb:.2f} | {a['prompt_processed']:,} → {b['prompt_processed']:,} "
                   f"| {dta:.2f} → {dtb:.2f} |")
    for g, ts in groups.items():
        if not ts:
            continue
        A, B = agg([ra[t] for t in ts]), agg([rb[t] for t in ts])
        out.append(f"| **{g} route ({','.join(ts)})** | | | | {A['generated']:,} → {B['generated']:,} "
                   f"| {A['wall']:,.0f} → {B['wall']:,.0f} ({pct(A['wall'], B['wall'])}) "
                   f"| {A['energy_kj']:.2f} → {B['energy_kj']:.2f} ({pct(A['energy_kj'], B['energy_kj'])}) "
                   f"| {A['processed']:,} → {B['processed']:,} | {A['dec_tps']:.2f} → {B['dec_tps']:.2f} |")
    return "\n".join(out)


def cache_stats(ss_by_task):
    """Steps after the first of each task: prefix identity, truly new tokens, processed tokens."""
    n = div = ident = unknown = new = proc = 0
    dec = {}
    for ss in ss_by_task.values():
        prev = None
        for s in ss:
            dec[s["kind"]] = dec.get(s["kind"], 0) + (s["decode_ms"] or 0)
            if prev is not None:
                n += 1
                pi = s.get("prefix_identical")
                div += pi is False
                ident += pi is True
                unknown += pi is None
                new += s["prompt_tokens"] - (prev["prompt_tokens"] + prev["generated"])
                proc += s["prompt_processed"]
            prev = s
    return dict(n=n, div=div, ident=ident, unknown=unknown, new=new, proc=proc,
                answer_share=dec.get("answer", 0) / max(sum(dec.values()), 1))


def t_cache(_=None):
    out = ["| Run | Where | Steps after the first | Prefix identical / diverged | Truly new tokens | Processed "
           "| Avoidable re-prefill | Answer-step share of decode time |", "|" + "---|" * 8]
    for d in CACHE_RUNS:
        c = cache_stats(steps(d))
        where = "host" if "host" in d else "Pi"
        av = c["proc"] - c["new"]
        out.append(f"| {d} | {where} | {c['n']} | {c['ident']} / {c['div']} | {c['new']:,} | {c['proc']:,} "
                   f"| {av:,} ({av / c['proc']:.0%}) | {c['answer_share']:.0%} |")
    return "\n".join(out)


def t_matched(sid):
    """Caching effect alone: on tasks whose route is the same, steps after the first, parent vs step."""
    par = STEPS[sid]["parent"]
    ts = same_route_tasks(par, sid)
    out = [f"| Tasks with the same route ({','.join(ts)}) | {par} | {sid} |", "|---|---|---|"]
    ca = cache_stats({t: steps(STEPS[par]["pi"])[t] for t in ts})
    cb = cache_stats({t: steps(STEPS[sid]["pi"])[t] for t in ts})
    out.append(f"| Steps after the first | {ca['n']} | {cb['n']} |")
    out.append(f"| Prefix identical / diverged | {ca['ident']} / {ca['div']} | {cb['ident']} / {cb['div']} |")
    out.append(f"| Truly new tokens | {ca['new']:,} | {cb['new']:,} |")
    out.append(f"| Prompt tokens processed | {ca['proc']:,} | {cb['proc']:,} |")
    out.append(f"| Avoidable re-prefill | {ca['proc'] - ca['new']:,} | {cb['proc'] - cb['new']:,} |")
    pa = sum(s["prefill_ms"] for t in ts for s in steps(STEPS[par]["pi"])[t][1:]) / 1e3
    pb = sum(s["prefill_ms"] for t in ts for s in steps(STEPS[sid]["pi"])[t][1:]) / 1e3
    out.append(f"| Prefill time on those steps s | {pa:.1f} | {pb:.1f} |")
    return "\n".join(out)


SMALL_BATCH = 64  # observed: every cached prefill of <=62 new tokens is slow, every one of >=71 is fast


def regime_rows(d):
    """Cached prefill steps of one run, split by how many tokens were actually processed."""
    out = {"small": [], "large": []}
    for ss in steps(d).values():
        for s in ss:
            if s["prompt_cached"] > 0 and s["prefill_ms"]:
                out["small" if s["prompt_processed"] <= SMALL_BATCH else "large"].append(s)
    return out


def t_prefill_regime(_=None):
    out = [f"| Run | New tokens per step | Steps | Range of new tokens | Tokens | Prefill s | t/s at depth 3–4k "
           "| t/s at depth ≥5k |", "|" + "---|" * 8]
    for d in ["f16-cache_p2", "q8-cache_p2", "f16-cache-append_p2", "q8-cache-append_p2", "s4-t3_n1", "s4b-fa0_n1"]:
        for g, ss in regime_rows(d).items():
            if not ss:
                continue
            tok, sec = sum(s["prompt_processed"] for s in ss), sum(s["prefill_ms"] for s in ss) / 1e3
            def rate(lo, hi):
                xs = [s for s in ss if lo <= s["prompt_tokens"] < hi]
                if not xs:
                    return "—"
                return f"{sum(s['prompt_processed'] for s in xs) / (sum(s['prefill_ms'] for s in xs) / 1e3):.1f}"
            lo, hi = min(s["prompt_processed"] for s in ss), max(s["prompt_processed"] for s in ss)
            label = f"≤{SMALL_BATCH}" if g == "small" else f">{SMALL_BATCH}"
            out.append(f"| {d} | {label} | {len(ss)} | {lo}–{hi} | {tok:,} | {sec:,.1f} | {rate(0, 5000)} "
                       f"| {rate(5000, 10 ** 6)} |")
    return "\n".join(out)


def t_host(_=None):
    rows = HOST_TABLE + ([("S5a on Arc GPU (Vulkan), cold task start", GPU_S5A)] if _gpu_done() else []) + \
        [("S5b: S5a + list cap 32, Arc GPU, cold task start", HOST_ONLY["S5b"]),
         ("S9: S5b client, LoRA-distilled Q8_0 weights, Arc GPU (discarded)", HOST_ONLY["S9"]),
         ("S9b: as S9, 1 training epoch (discarded)", HOST_ONLY["S9b"]),
         ("S7: Q4_K_M, plain (discarded)", STEPS["S7"]["host"]),
         ("S7: Q4_K_M, imatrix on own dev traces (chosen variant, discarded)", HOST_ONLY["S7-imat-own"]),
         ("S7: Q4_K_M, imatrix on wikitext-2 (discarded)", HOST_ONLY["S7-imat-generic"]),
         ("S10: S8 + answer cap 48 (kept)", STEPS["S10"]["host"]),
         ("S11: S10 + n-gram speculative decoding (kept)", STEPS["S11"]["host"])]
    return _host_rows(rows)


def t_full_pi(_=None):
    """Pi runs over the full test split, and both runs restricted to the tasks the baseline finished."""
    base = sessions(FULL_PI[0][1])
    out = ["| Run | Tasks | " + " | ".join(h for h, _, _ in PI_COLS) + " |", "|" + "---|" * (len(PI_COLS) + 2)]
    for label, dirs in FULL_PI:
        rows = sessions(dirs)
        groups = [("all", list(rows.values()))]
        if dirs != FULL_PI[0][1]:
            groups.append(("baseline's 5", [rows[t] for t in base if t in rows]))
        for name, rs in groups:
            out.append(f"| {label} | {name} ({len(rs)}) | " + " | ".join(pi_cells(agg(rs))) + " |")
    return "\n".join(out)


def t_harness_pi(_=None):
    out = ["| Step | " + " | ".join(h for h, _, _ in PI_COLS) + " |", "|" + "---|" * (len(PI_COLS) + 1)]
    for label, dirs in HARNESS_PI:
        out.append(f"| {label} | " + " | ".join(pi_cells(agg(list(sessions(dirs).values())))) + " |")
    return "\n".join(out)


def t_harness_pi_paired(_=None):
    out = ["| Run | " + " | ".join(h for h, _, _ in PI_COLS) + " |", "|" + "---|" * (len(PI_COLS) + 1)]
    for label, dirs in HARNESS_PI_PAIRED:
        out.append(f"| {label} | " + " | ".join(pi_cells(agg(list(sessions(dirs).values())))) + " |")
    return "\n".join(out)


def t_first_call(_=None):
    """Time to first call: cold = process start -> first call of the first task; warm = session start -> first call
    (first task, then the mean and range over the other tasks); plus first-request prompt tokens of the first task."""
    out = ["| Run | Cold s (first task) | Warm s, first task | Warm s, other tasks (mean, range) "
           "| First request of first task: new / cached tokens, prefill s |", "|---|---|---|---|---|"]
    for label, d in FIRST_CALL:
        ss = [json.loads(l) for l in (RUNS / d / "sessions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        first = ss[0]
        rest = [s["warm_time_to_first_call_s"] for s in ss[1:] if s.get("warm_time_to_first_call_s") is not None]
        st = next(json.loads(l) for l in (RUNS / d / "steps.jsonl").read_text(encoding="utf-8").splitlines()
                  if l.strip() and json.loads(l)["task"] == first["task"])
        other = f"{sum(rest) / len(rest):.1f} ({min(rest):.1f}–{max(rest):.1f})" if rest else "—"
        out.append(f"| {label} (`{d}`) | {first['cold_time_to_first_call_s']} | {first['warm_time_to_first_call_s']} "
                   f"| {other} | {st['prompt_processed']:,} / {st['prompt_cached'] or 0:,}, {st['prefill_ms'] / 1000:.1f} |")
    return "\n".join(out)


def t_dev(_=None):
    return _host_rows(DEV_TABLE, split=True)


def _host_rows(rows, split=False):
    out = ["| Config | Run | Sessions ok | Turn acc | Validity | Context overflows | Prompt tok processed "
           "| Generated tok |", "|" + "---|" * 8]
    for label, d in rows:
        allr = list(sessions(d).values())
        groups = [("", allr)] + ([(" — BFCL", [r for r in allr if not r["task"].startswith("custom")]),
                                  (" — custom", [r for r in allr if r["task"].startswith("custom")])] if split else [])
        for suffix, rs in groups:
            a = agg(rs)
            out.append(f"| {label}{suffix} | `{d}` | {a['success']}/{a['n']} | {a['turn_ok']}/{a['turns']} = "
                       f"{a['turn_ok'] / a['turns']:.3f} | {a['valid']}/{a['calls']} | {a['overflows']} "
                       f"| {a['processed']:,} | {a['generated']:,} |")
    return "\n".join(out)


def host_dir(sid):
    return STEPS[sid]["host"] if sid in STEPS else HOST_ONLY.get(sid, sid)


def host_task_changes(pa, pb):
    """Host tasks where per-turn correctness, error or route differ between two steps' host twins."""
    A, B = sessions(host_dir(pa)), sessions(host_dir(pb))
    SA, SB = steps(host_dir(pa)), steps(host_dir(pb))
    rows = []
    for t in A:
        a, b = A[t], B[t]
        ca, cb = sum(map(bool, a["per_turn_correct"])), sum(map(bool, b["per_turn_correct"]))
        rows.append(dict(t=t, route=route(SA[t]) == route(SB[t]), ptc=a["per_turn_correct"] == b["per_turn_correct"],
                         ca=ca, cb=cb, n=a["turns"], ea=a["error"], eb=b["error"], ga=a["generated"],
                         gb=b["generated"]))
    return rows


def t_host_changes(arg):
    pa, pb = arg.split(">")
    rows = host_task_changes(pa, pb)
    ch = [r for r in rows if not r["route"] or not r["ptc"] or r["ea"] != r["eb"]]
    out = [f"| Host task | Route | Per-turn correct {pa} → {pb} | Error {pa} → {pb} | Generated tok |",
           "|---|---|---|---|---|"]
    for r in ch:
        out.append(f"| {r['t']} | {'same' if r['route'] else 'changed'} | {r['ca']}/{r['n']} → {r['cb']}/{r['n']}"
                   f"{'' if r['ptc'] else ' **(differs)**'} | {r['ea'] or '—'} → {r['eb'] or '—'} "
                   f"| {r['ga']:,} → {r['gb']:,} |")
    out.append(f"\n{len(rows) - len(ch)} of {len(rows)} host tasks have the same route, the same per-turn "
               f"correctness and the same error; the {len(ch)} listed above differ in at least one of these.")
    return "\n".join(out)


def spot_rows():
    rows = []
    for sid, p, h in SPOT_PAIRS:
        P, H = sessions(p), sessions(h)
        for t, a in P.items():
            b = H[t]
            rows.append(dict(sid=sid, p=p, h=h, t=t, ptc=a["per_turn_correct"] == b["per_turn_correct"],
                             err=a["error"] == b["error"], ok=a["session_success"] == b["session_success"],
                             gp=a["generated"], gh=b["generated"],
                             route=route(steps(p)[t]) == route(steps(h)[t])))
    return rows


def t_spot(_=None):
    rows = spot_rows()
    out = ["| Step | Pi run | Host twin | Tasks | Per-turn correct identical | Error identical "
           "| Same call route | Generated tok identical | Max generated-token gap |", "|" + "---|" * 9]
    for sid, p, h in SPOT_PAIRS:
        rs = [r for r in rows if r["p"] == p]
        gap = max(abs(r["gp"] - r["gh"]) / r["gh"] for r in rs)
        worst = max(rs, key=lambda r: abs(r["gp"] - r["gh"]) / r["gh"])
        out.append(f"| {sid} | `{p}` | `{h}` | {','.join(r['t'] for r in rs)} | {sum(r['ptc'] for r in rs)}/{len(rs)} "
                   f"| {sum(r['err'] for r in rs)}/{len(rs)} | {sum(r['route'] for r in rs)}/{len(rs)} "
                   f"| {sum(r['gp'] == r['gh'] for r in rs)}/{len(rs)} "
                   f"| {gap:.1%}{f' (task {worst['t']}: {worst['gp']} vs {worst['gh']})' if gap else ''} |")
    n = len(rows)
    out.append(f"| **All** | {len(SPOT_PAIRS)} Pi runs | | {n} task pairs | **{sum(r['ptc'] for r in rows)}/{n}** "
               f"| **{sum(r['err'] for r in rows)}/{n}** | **{sum(r['route'] for r in rows)}/{n}** "
               f"| {sum(r['gp'] == r['gh'] for r in rows)}/{n} "
               f"| {max(abs(r['gp'] - r['gh']) / r['gh'] for r in rows):.1%} |")
    return "\n".join(out)


def t_microbench(_=None):
    out = ["| Weights | File size | pp t/s @0 | @2048 | @4096 | tg t/s @0 | @2048 | @4096 | Effective BW at tg@0 "
           "| Mean W | Run |", "|" + "---|" * 11]
    for name, d in MICROBENCH:
        rs = load(next((BENCH / d).glob("bench_*.jsonl")))
        get = lambda p, g, dep: next(r["avg_ts"] for r in rs if r["n_prompt"] == p and r["n_gen"] == g
                                     and r["n_depth"] == dep)
        size = rs[0]["model_size"]
        man = json.load(open(BENCH / d / "manifest.json"))["runs"][0]["cmd"]
        reps = man[man.index("-r") + 1] if "-r" in man else "?"
        e = load(BENCH / d / "energy.jsonl")[0]
        pp = [get(128, 0, x) for x in (0, 2048, 4096)]
        tg = [get(0, 32, x) for x in (0, 2048, 4096)]
        out.append(f"| {name} | {size / 1e9:.2f} GB | " + " | ".join(f"{x:.2f}" for x in pp) + " | "
                   + " | ".join(f"{x:.2f}" for x in tg) + f" | {size * tg[0] / 1e9:.1f} GB/s | {e['mean_w']:.2f} "
                   f"| `bench/{d}` (r={reps}) |")
    return "\n".join(out)


def memory(name):
    log = (ROOT / "results" / dict(MEMORY_LOGS)[name]).read_text(encoding="utf-8", errors="replace")
    rows = {}
    for m in re.finditer(r"\|\s+- (\S+)\s+\|\s+(\d+) =\s+(\d+) \+\s+(\d+) \+\s+(\d+)", log):
        rows.setdefault(m.group(1), tuple(int(x) for x in m.group(2, 3, 4, 5)))
    return rows


def t_memory(_=None):
    out = ["| Weights | Buffer | Total MiB | Model MiB | Context (KV) MiB | Compute MiB |", "|---|---|---|---|---|---|"]
    for name, _ in MEMORY_LOGS:
        for buf, (tot, mod, ctx, comp) in memory(name).items():
            out.append(f"| {name} | {buf} | {tot:,} | {mod:,} | {ctx:,} | {comp:,} |")
    return "\n".join(out)


def s4_data():
    def latest(tag):
        ds = sorted(BENCH.glob(f"{tag}_2*"))
        return ds[-1] if ds else None
    res = []
    for s in S4_SETTINGS:
        dd, dm = latest(f"thr-dec-{s}"), latest(f"thr-{s}")
        if dd is None:
            continue
        rs = load(next(dd.glob("bench_*.jsonl")))
        tg = next(r["avg_ts"] for r in rs if r["n_gen"] > 0 and r["n_depth"] == 0)
        e = load(dd / "energy.jsonl")[0]
        row = dict(s=s, dir=dd.name, tg=tg, w=e["mean_w"], jpt=e["mean_w"] / tg, thr=e.get("throttled_bits"),
                   tmax=e.get("temp_max_c"), forced=(dd / "FORCED").exists())
        if dm is not None:
            rm = load(next(dm.glob("bench_*.jsonl")))
            for r in rm:
                key = ("pp" if r["n_prompt"] else "tg") + f"@{r['n_depth']}"
                row[key] = r["avg_ts"]
            row["mdir"] = dm.name
        res.append(row)
    return res


def s4_verdict(res):
    fastest = max(res, key=lambda r: r["tg"])
    frugal = min(res, key=lambda r: r["jpt"])
    keep = frugal if frugal["tg"] >= (1 - S4_TOLERANCE) * fastest["tg"] else fastest
    return fastest, frugal, keep


def t_s4(_=None):
    res = s4_data()
    if not res:
        return ("*Pending.* No `results/bench/thr-dec-*` runs found yet. Copy the Night 0 bench folders "
                "(`thr-t*`, `thr-t3-pin123`, `thr-dec-t*`, `thr-dec-t3-pin123`) from the Pi to `results/bench/` "
                "and re-run `py -3 analysis/lineage.py`; this section then fills itself in.")
    out = ["| Setting | Decode-only tg t/s @0 | Mean W (decode-only run) | Decode J/token | pp t/s @0 | pp @4096 "
           "| tg t/s @0 | tg @4096 | Tmax °C | Throttled | Runs |", "|" + "---|" * 11]
    for r in res:
        g = lambda k: f"{r[k]:.2f}" if k in r else "—"
        out.append(f"| {r['s']} | {r['tg']:.2f} | {r['w']:.2f} | {r['jpt']:.3f} | {g('pp@0')} | {g('pp@4096')} "
                   f"| {g('tg@0')} | {g('tg@4096')} | {r['tmax'] or 0:.1f} | {r['thr']}{' FORCED' if r['forced'] else ''} "
                   f"| `{r['dir']}`{', `' + r['mdir'] + '`' if 'mdir' in r else ''} |")
    fastest, frugal, keep = s4_verdict(res)
    rr = {r["s"]: r for r in res}
    out.append("")
    out.append(f"Pre-registered rule (depth 0) result: fastest decode = **{fastest['s']}** ({fastest['tg']:.2f} t/s); lowest decode J/token = "
               f"**{frugal['s']}** ({frugal['jpt']:.3f} J/token, {frugal['tg']:.2f} t/s = "
               f"{frugal['tg'] / fastest['tg']:.1%} of the fastest). It would keep **{keep['s']}**, rejected by the depth check below.")
    # Depth check: the rule above only looks at depth 0. Sessions decode at 3-7k tokens of context.
    deep = [r for r in res if "tg@4096" in r]
    if deep:
        f4 = max(deep, key=lambda r: r["tg@4096"])
        near = [r for r in deep if r["tg@4096"] >= (1 - S4_TOLERANCE) * f4["tg@4096"]]
        k4 = min(near, key=lambda r: (_mean_w(r["mdir"]), r["s"] != r["s"].split("-")[0]))
        out.append(f"\nDepth check (tg at 4096 tokens of context, from the `thr-*` runs): {keep['s']} decodes at "
                   f"{rr[keep['s']].get('tg@4096', float('nan')):.2f} t/s vs {f4['tg@4096']:.2f} for the fastest "
                   f"({f4['s']}), {rr[keep['s']].get('tg@4096', 0) / f4['tg@4096']:.0%} of it. Same rule applied at "
                   f"4096 (speed = tg@4096, tie-break = lower mean W of the `thr-*` run, unpinned first): within 5% are "
                   f"{', '.join(r['s'] for r in near)}; keep **{k4['s']}** ({k4['tg@4096']:.2f} t/s, "
                   f"{_mean_w(k4['mdir']):.2f} W).")
    if S4_CHOSEN in rr and S4_PREV in rr:
        a, b = rr[S4_PREV], rr[S4_CHOSEN]
        d = lambda k: f"{b[k]:.2f} vs {a[k]:.2f} ({(b[k] - a[k]) / a[k]:+.0%})" if k in a and k in b else "n/a"
        out.append(f"\n**Kept: {S4_CHOSEN}** (was {S4_PREV} in S0–S2a). {S4_CHOSEN} vs {S4_PREV}: tg@4096 {d('tg@4096')} t/s, "
                   f"pp@4096 {d('pp@4096')} t/s, tg@0 {d('tg@0')} t/s, pp@0 {d('pp@0')} t/s; decode-only mean W "
                   f"{d('w')}, decode J/token {d('jpt')}; `thr-*` run mean W {_mean_w(b['mdir']):.2f} vs "
                   f"{_mean_w(a['mdir']):.2f}.")
    if any(r["thr"] not in (None, "0x0") or r["forced"] for r in res):
        out.append("\n**Warning:** at least one run was throttled or forced; do not accept S4 until it is re-run.")
    return "\n".join(out)


def _mean_w(bench_dir):
    e = BENCH / bench_dir / "energy.jsonl"
    return load(e)[0]["mean_w"] if e.exists() else float("nan")


def t_kv(_=None):
    """Night 0 KV-cache / flash-attention benches (Q8_0, 4 threads, pp512 / tg128, one rep)."""
    out = ["| Bench | Flash attn | K / V cache | Depth | pp t/s | tg t/s | Mean W | Peak RSS GiB | Exit | Throttled |",
           "|" + "---|" * 10]
    for tag in KV_BENCH:
        ds = sorted(BENCH.glob(f"{tag}_2*"))
        if not ds:
            out.append(f"| `{tag}` | | | | *not copied yet* | | | | | |")
            continue
        d = ds[-1]
        man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {"runs": [{}]}
        run = man["runs"][-1]
        cmd = " ".join(run.get("cmd", []))
        fa = "off" if "-fa off" in cmd else "on"
        kv = "q8_0 / q4_0" if "q8q4" in tag else "q8_0 / q8_0" if "q8q8" in tag else "f16 / f16"
        rs = load(next(d.glob("bench_*.jsonl"))) if next(d.glob("bench_*.jsonl")).stat().st_size else []
        by = {}
        for r in rs:
            by.setdefault(r["n_depth"], {})["pp" if r["n_prompt"] else "tg"] = r["avg_ts"]
        rss = (run.get("peak_rss_kb") or 0) / 1024 ** 2
        ex = run.get("exit_code")
        e = d / "energy.jsonl"
        mins = load(e)[0]["duration_s"] / 60 if e.exists() and e.stat().st_size else float("nan")
        why = {137: f" (killed: out of memory after {mins:.0f} min)",
               143: f" (stopped by us after {mins:.0f} min, depth fill unfinished)"}.get(ex, "")
        common = (f"{_mean_w(d.name):.2f} | {rss:.2f} | {ex if ex != 0 else 'ok'}"
                  f"{why} | {run.get('throttled_after')} |")
        if not by:
            out.append(f"| `{d.name}` | {fa} | {kv} | {','.join(map(str, sorted(set(int(x) for x in cmd.split('-d ')[1].split()[0].split(',')))))} "
                       f"| — | — | {common}")
        for dep in sorted(by):
            out.append(f"| `{d.name}` | {fa} | {kv} | {dep} | {by[dep].get('pp', float('nan')):.2f} "
                       f"| {by[dep].get('tg', float('nan')):.2f} | {common}")
    return "\n".join(out)


def t_oracle_sizes(_=None):
    out = ["| Tool outputs shown to the model | Turns | Turns over 16k (BFCL / custom) | Largest prompt (BFCL / custom) | Run |",
           "|---|---|---|---|---|"]
    for label, d in ORACLE_SIZES:
        R = load(RUNS / d / "oracle_turns.jsonl")
        big = lambda r: (r["max_prompt_tokens"] or 0) >= 16384
        b = [r for r in R if not r["custom"]]
        c = [r for r in R if r["custom"]]
        mx = lambda X: max((r["max_prompt_tokens"] or 0) for r in X) if X else 0
        out.append(f"| {label} | {len(R)} | {sum(map(big, R))} ({sum(map(big, b))} / {sum(map(big, c))}) "
                   f"| {mx(b):,} / {mx(c):,} | `{d}` |")
    return "\n".join(out)


def _gpu_done():
    p = RUNS / GPU_S5A / "sessions.jsonl"
    return p.exists() and len(load(p)) == 15


def t_gpu_vs_cpu(_=None):
    """Same tasks, CPU vs Arc GPU (and warm vs cold task start): per-task scores."""
    cpu, cold = sessions(HOST_ONLY["S5a"]), sessions(COLD_S5A_PARTIAL)
    gpu = sessions(GPU_S5A) if (RUNS / GPU_S5A / "sessions.jsonl").exists() else {}
    out = ["| Task | CPU warm (S5a) | CPU cold | GPU cold | Same score? |", "|---|---|---|---|---|"]
    sc = lambda r: f"{sum(map(bool, r['per_turn_correct']))}/{r['turns']}{' ok' if r['session_success'] else ''}"
    same = n = 0
    for t, a in cpu.items():
        cells = [sc(a), sc(cold[t]) if t in cold else "—", sc(gpu[t]) if t in gpu else "—"]
        others = [x for x in cells[1:] if x != "—"]
        eq = all(x == cells[0] for x in others) if others else None
        if eq is not None:
            n += 1
            same += eq
        out.append(f"| {t} | " + " | ".join(cells) + f" | {'—' if eq is None else 'yes' if eq else '**no**'} |")
    out.append(f"\n{same}/{n} compared tasks have identical per-turn scores and session result."
               + ("" if _gpu_done() else f" GPU run in progress ({len(gpu)}/15 tasks)."))
    return "\n".join(out)


TABLES = {"PI_TABLE": t_pi_table, "PI_CUSTOM": t_pi_custom, "DELTA": t_delta, "ROUTES": t_routes, "CACHE_TABLE": t_cache,
          "MATCHED": t_matched, "HOST_TABLE": t_host, "HOST_CHANGES": t_host_changes, "SPOT_TABLE": t_spot,
          "PREFILL_REGIME": t_prefill_regime, "MICROBENCH": t_microbench, "MEMORY": t_memory, "S4_TABLE": t_s4,
          "KV_TABLE": t_kv, "ORACLE_SIZES": t_oracle_sizes, "GPU_VS_CPU": t_gpu_vs_cpu, "DEV_TABLE": t_dev, "FULL_PI": t_full_pi,
          "HARNESS_DEV": lambda _=None: _host_rows(HARNESS_DEV, split=True),
          "HARNESS_TEST": lambda _=None: _host_rows(HARNESS_TEST), "HARNESS_PI": t_harness_pi,
          "HARNESS_PI_PAIRED": t_harness_pi_paired, "FIRST_CALL": t_first_call}


# ---------------------------------------------------------------------------------------------- values
def values():
    v = {}
    A = {s: agg(pi_rows(s)) for s in STEPS}
    for s, a in A.items():
        for k, x in a.items():
            v[f"{s}.{k}"] = f"{x:.1f}" if k == "tmax" else (f"{x:,.0f}" if isinstance(x, float) and x >= 100 else
                             f"{x:.2f}" if isinstance(x, float) else f"{x:,}" if isinstance(x, int) else x)
    for s in LINEAGE[1:] + ["S2a-F16"]:
        p = STEPS[s]["parent"]
        for k in ("wall", "energy_kj", "prefill", "decode", "processed", "dec_tps", "generated", "mean_w"):
            v[f"{s}.{k}_x"] = fmt_ratio(A[p][k], A[s][k])
            v[f"{s}.{k}_pct"] = pct(A[p][k], A[s][k])
    # S0: per-task wall clock, for the coverage caveat
    w0 = [r["wall_s"] / 3600 for r in pi_rows("S0")]
    v["S0.h_per_task_mean"] = f"{statistics.mean(w0):.1f}"
    v["S0.h_per_task_median"] = f"{statistics.median(w0):.1f}"
    v["S0.h_per_task_min"] = f"{min(w0):.1f}"
    v["S0.h_per_task_max"] = f"{max(w0):.1f}"
    v["S0.h_rest_est"] = f"{statistics.mean(w0) * 10:.0f}"
    v["S0.prefill_share"] = f"{A['S0']['prefill'] / A['S0']['wall']:.0%}"
    v["S1.prefill_share"] = f"{A['S1']['prefill'] / A['S1']['wall']:.0%}"
    v["S2.decode_share"] = f"{A['S2']['decode'] / A['S2']['wall']:.0%}"
    # cold / warm time to first call
    cold = lambda s: [r["cold_time_to_first_call_s"] for r in pi_rows(s) if r.get("cold_time_to_first_call_s")]
    v["S0.cold"] = f"{min(cold('S0')):,.0f}–{max(cold('S0')):,.0f}"
    v["S1.cold"] = f"{min(cold('S1')):,.0f}–{max(cold('S1')):,.0f}"
    warm2 = [r["warm_time_to_first_call_s"] for r in pi_rows("S2") if not r.get("cold_time_to_first_call_s")]
    warm2f = [r["warm_time_to_first_call_s"] for r in pi_rows("S2") if r.get("cold_time_to_first_call_s")]
    v["S2.warm_first"] = f"{min(warm2f):.0f}–{max(warm2f):.0f}"
    v["S2.warm_later"] = f"{min(warm2):.0f}–{max(warm2):.0f}"
    # output identity S1 vs S2 on the Pi
    s1, s2 = steps(STEPS["S1"]["pi"]), steps(STEPS["S2"]["pi"])
    pairs = [(a["output"], b["output"]) for t in PI_TASKS for a, b in zip(s1[t], s2[t])]
    v["S2.same_outputs"] = f"{sum(a == b for a, b in pairs)}/{len(pairs)}"
    v["S2.same_len"] = str(all(len(s1[t]) == len(s2[t]) for t in PI_TASKS))
    # host trajectories S0 vs S1
    ch = host_task_changes("S0", "S1")
    v["S1.host_route_changed"] = str(sum(not r["route"] for r in ch))
    v["S1.host_gen_changed"] = str(sum(r["ga"] != r["gb"] for r in ch))
    v["host.n"] = str(len(ch))
    # microbench ratios
    mb = {}
    for name, d in MICROBENCH:
        rs = load(next((BENCH / d).glob("bench_*.jsonl")))
        mb[name] = {(r["n_prompt"], r["n_gen"], r["n_depth"]): r["avg_ts"] for r in rs}
        mb[name]["size"] = rs[0]["model_size"]
    v["mb.bf16_bw"] = f"{mb['BF16']['size'] * mb['BF16'][(0, 32, 0)] / 1e9:.1f}"
    v["mb.f16_bw"] = f"{mb['F16']['size'] * mb['F16'][(0, 32, 0)] / 1e9:.1f}"
    v["mb.q8_bw"] = f"{mb['Q8_0']['size'] * mb['Q8_0'][(0, 32, 0)] / 1e9:.1f}"
    v["mb.bf16_pp"] = f"{mb['BF16'][(128, 0, 0)]:.2f}"
    v["mb.q8_tg_x"] = f"{mb['Q8_0'][(0, 32, 0)] / mb['F16'][(0, 32, 0)]:.2f}"
    v["mb.q8_tg4k_x"] = f"{mb['Q8_0'][(0, 32, 4096)] / mb['F16'][(0, 32, 4096)]:.2f}"
    v["mb.q8_pp_x"] = f"{mb['Q8_0'][(128, 0, 0)] / mb['F16'][(128, 0, 0)]:.2f}"
    v["mb.f16_tg"] = f"{mb['F16'][(0, 32, 0)]:.2f}"
    v["mb.q8_tg"] = f"{mb['Q8_0'][(0, 32, 0)]:.2f}"
    v["mb.f16_tg_drop4k"] = f"{1 - mb['F16'][(0, 32, 4096)] / mb['F16'][(0, 32, 0)]:.0%}"
    v["mb.q8_tg_drop4k"] = f"{1 - mb['Q8_0'][(0, 32, 4096)] / mb['Q8_0'][(0, 32, 0)]:.0%}"
    v["mb.size_ratio"] = f"{mb['F16']['size'] / mb['Q8_0']['size']:.2f}"
    m16, m8 = memory("F16"), memory("Q8_0")
    v["mem.kv"] = f"{m16['Host'][2]:,}"
    v["mem.f16_model"] = f"{m16['Host'][1]:,}"
    v["mem.q8_host_model"] = f"{m8['Host'][1]:,}"
    v["mem.q8_repack"] = f"{m8['CPU_REPACK'][1]:,}"
    # server ready (load) time per Pi run
    def ready(dirs):
        return [json.load(open(f))["server_ready_s"] for d in dirs for f in sorted((RUNS / d).glob("run_*.json"))]
    for s in ("S2", "S3", "S2a"):
        r = ready(STEPS[s]["pi"])
        v[f"{s}.ready"] = f"{min(r):.0f}–{max(r):.0f}"
    # cache statistics
    for s in ("S2", "S3", "S2a", "S2a-F16"):
        c = cache_stats(steps(STEPS[s]["pi"]))
        v[f"{s}.c_n"], v[f"{s}.c_div"], v[f"{s}.c_ident"] = str(c["n"]), str(c["div"]), str(c["ident"])
        v[f"{s}.c_avoid"] = f"{c['proc'] - c['new']:,}"
        v[f"{s}.c_avoid_pct"] = f"{(c['proc'] - c['new']) / c['proc']:.0%}"
        v[f"{s}.answer_share"] = f"{c['answer_share']:.0%}"
    # S2a residual re-prefill: 1 token per step, plus steps where the spliced text re-tokenizes differently
    for s in ("S2a", "S2a-F16"):
        extra = []
        for ss in steps(STEPS[s]["pi"]).values():
            for p, x in zip(ss, ss[1:]):
                extra.append((x["prompt_processed"] - (x["prompt_tokens"] - p["prompt_tokens"] - p["generated"]), p, x))
        big = [e for e in extra if e[0] > 1]
        v[f"{s}.extra_one"] = str(sum(e[0] == 1 for e in extra))
        v[f"{s}.extra_n"] = str(len(extra))
        v[f"{s}.extra_big"] = "; ".join(f"task {tkey(x['task'])} turn {x['turn']} step {x['step']}: {e:,} tokens "
                                        f"(previous step stop={p['stop_type']}, {p['generated']} tokens)"
                                        for e, p, x in big) or "none"
        v[f"{s}.extra_big_sum"] = f"{sum(e[0] for e in big):,}"
    ovf_tools = set()
    for s in LINEAGE:
        st = steps(STEPS[s]["pi"])
        for t, r in sessions(STEPS[s]["pi"]).items():
            if r.get("error") == "context_overflow":
                ovf_tools |= {c["name"] for c in st[t][-1]["calls"]}
    v["pi.overflow_tools"] = ", ".join(f"`{x}`" for x in sorted(ovf_tools))
    v["sys_prompt_tok"] = f"{min(ss[0]['prompt_tokens'] for ss in steps(STEPS['S2']['pi']).values()):,}"
    v["S2a.fallbacks"] = str(sum(s.get("prompt_mode") == "rendered_fallback"
                                 for d in (STEPS["S2a"]["pi"][0], STEPS["S2a"]["host"])
                                 for ss in steps(d).values() for s in ss))
    # small-batch prefill regime
    for s in ("S2", "S3", "S2a"):
        r = regime_rows(STEPS[s]["pi"][0])
        v[f"{s}.small_share"] = f"{len(r['small']) / (len(r['small']) + len(r['large'])):.0%}"
        v[f"{s}.small_n"] = str(len(r["small"]))
        v[f"{s}.small_sec"] = f"{sum(x['prefill_ms'] for x in r['small']) / 1e3:,.0f}"
    allr = [regime_rows(STEPS[s]["pi"][0]) for s in ("S2", "S3", "S2a", "S2a-F16")]
    v["regime.small_max"] = str(max(x["prompt_processed"] for r in allr for x in r["small"]))
    v["regime.large_min"] = str(min(x["prompt_processed"] for r in allr for x in r["large"]))

    def pooled(g, lo, hi):
        xs = [x for r in allr for x in r[g] if lo <= x["prompt_tokens"] < hi]
        return f"{sum(x['prompt_processed'] for x in xs) / (sum(x['prefill_ms'] for x in xs) / 1e3):.1f}"
    v["regime.small_3k"], v["regime.small_5k"] = pooled("small", 0, 5000), pooled("small", 5000, 10 ** 6)
    v["regime.large_3k"], v["regime.large_5k"] = pooled("large", 0, 5000), pooled("large", 5000, 10 ** 6)
    for s in ("S3", "S2a"):
        v[f"{s}.max_prompt"] = f"{max(x['prompt_tokens'] for ss in steps(STEPS[s]['pi']).values() for x in ss):,}"
    # size / KV arithmetic (KV bytes per token from the GGUF: 2 * L * H_kv * d_h * 2 bytes)
    kv_tok = 2 * 28 * 8 * 128 * 2
    v["kv.per_tok_kib"] = f"{kv_tok / 1024:.0f}"
    v["kv.4k_mib"] = f"{kv_tok * 4096 / 2 ** 20:.0f}"
    v["kv.4k_f16_pct"] = f"{kv_tok * 4096 / mb['F16']['size']:.0%}"
    v["kv.4k_q8_pct"] = f"{kv_tok * 4096 / mb['Q8_0']['size']:.0%}"
    v["mb.saving_gib"] = f"{(mb['F16']['size'] - mb['Q8_0']['size']) / 2 ** 30:.2f}"
    v["S3.rss_drop"] = f"{A['S2']['peak_rss_gib'] - A['S3']['peak_rss_gib']:.2f}"
    d113 = divergence(steps(STEPS["S3"]["pi"])["113"], steps(STEPS["S2a"]["pi"])["113"])
    v["S2a.think_tokens"] = str(d113["pb"] - d113["pa"])
    # S3 vs S2 and S2a vs S3: route analysis
    for s in ("S3", "S2a", "S2a-F16"):
        p = STEPS[s]["parent"]
        same = same_route_tasks(p, s)
        changed = [t for t in PI_TASKS if t not in same]
        v[f"{s}.same_tasks"] = ", ".join(same)
        v[f"{s}.changed_tasks"] = ", ".join(changed)
        A2, B2 = agg(pi_rows(p, same)), agg(pi_rows(s, same))
        v[f"{s}.same_wall"] = f"{A2['wall']:,.0f} → {B2['wall']:,.0f} s ({pct(A2['wall'], B2['wall'])})"
        v[f"{s}.same_energy"] = f"{A2['energy_kj']:.2f} → {B2['energy_kj']:.2f} kJ ({pct(A2['energy_kj'], B2['energy_kj'])})"
        v[f"{s}.same_gen"] = f"{A2['generated']:,} → {B2['generated']:,}"
        v[f"{s}.same_dec_tps"] = f"{A2['dec_tps']:.2f} → {B2['dec_tps']:.2f}"
        v[f"{s}.same_dec_x"] = f"{B2['dec_tps'] / A2['dec_tps']:.2f}"
        v[f"{s}.same_processed"] = f"{A2['processed']:,} → {B2['processed']:,}"
        A3, B3 = agg(pi_rows(p, changed)), agg(pi_rows(s, changed))
        v[f"{s}.changed_wall"] = f"{A3['wall']:,.0f} → {B3['wall']:,.0f} s"
        v[f"{s}.changed_gen"] = f"{A3['generated']:,} → {B3['generated']:,}"
        v[f"{s}.dwall_same"] = f"{B2['wall'] - A2['wall']:+,.0f}"
        v[f"{s}.dwall_changed"] = f"{B3['wall'] - A3['wall']:+,.0f}"
        v[f"{s}.dwall"] = f"{A[s]['wall'] - A[p]['wall']:+,.0f}"
        for t in PI_TASKS:
            ra, rb = sessions(STEPS[p]["pi"])[t], sessions(STEPS[s]["pi"])[t]
            v[f"{s}.t{t}.gen"] = f"{ra['generated']:,} → {rb['generated']:,}"
            v[f"{s}.t{t}.wall"] = f"{ra['wall_s']:,.0f} → {rb['wall_s']:,.0f} s"
            v[f"{s}.t{t}.dwall"] = f"{rb['wall_s'] - ra['wall_s']:+,.0f}"
            v[f"{s}.t{t}.ovf"] = f"{ra['error'] or 'none'} → {rb['error'] or 'none'}"
            dv = divergence(steps(STEPS[p]["pi"])[t], steps(STEPS[s]["pi"])[t])
            if dv:
                v[f"{s}.t{t}.div"] = f"turn {dv['turn']} step {dv['step']}"
                v[f"{s}.t{t}.div_a"], v[f"{s}.t{t}.div_b"] = dv["a"], dv["b"]
                v[f"{s}.t{t}.div_p"] = f"{dv['pa']:,} → {dv['pb']:,}" if dv["pa"] and dv["pb"] else "n/a"
    # S2a, task 113 in detail (the step after the divergence)
    s113 = steps(STEPS["S2a"]["pi"])["113"]
    big = max(s113, key=lambda s: s["generated"])
    v["S2a.t113.big_step"] = f"turn {big['turn']} step {big['step']}"
    v["S2a.t113.big_gen"] = f"{big['generated']}"
    v["S2a.t113.big_stop"] = big["stop_type"]
    v["S2a.t113.big_prompt"] = f"{big['prompt_tokens']:,}"
    v["S2a.t113.big_proc"] = f"{big['prompt_processed']:,}"
    v["S2a.t113.big_time"] = f"{(big['prefill_ms'] + big['decode_ms']) / 1e3:,.0f}"
    # S3, task 130 answer step at the cap under F16
    s130 = steps(STEPS["S2"]["pi"])["130"]
    big = max(s130, key=lambda s: s["generated"])
    v["S2.t130.big_gen"], v["S2.t130.big_stop"] = str(big["generated"]), big["stop_type"]
    v["S2.t130.big_time"] = f"{(big['prefill_ms'] + big['decode_ms']) / 1e3:,.0f}"
    big3 = steps(STEPS["S3"]["pi"])["130"][s130.index(big)]
    v["S3.t130.same_gen"] = str(big3["generated"])
    # spot check summary
    sr = spot_rows()
    v["spot.n"] = str(len(sr))
    v["spot.ptc"] = str(sum(r["ptc"] for r in sr))
    v["spot.err"] = str(sum(r["err"] for r in sr))
    v["spot.route"] = str(sum(r["route"] for r in sr))
    v["spot.gen_eq"] = str(sum(r["gp"] == r["gh"] for r in sr))
    v["spot.gen_max"] = f"{max(abs(r['gp'] - r['gh']) / r['gh'] for r in sr):.1%}"
    v["spot.runs"] = str(len(SPOT_PAIRS))
    # host
    H = {s: agg(list(sessions(STEPS[s]["host"]).values())) for s in STEPS}
    for s, a in H.items():
        v[f"H{s}.turn"] = f"{a['turn_ok']}/{a['turns']}"
        v[f"H{s}.ok"] = f"{a['success']}/{a['n']}"
        v[f"H{s}.valid"] = f"{a['valid']}/{a['calls']}"
        v[f"H{s}.ovf"] = str(a["overflows"])
    hc = host_task_changes("S3", "S2a")
    v["S2a.host_route_changed"] = str(sum(not r["route"] for r in hc))
    v["S2a.host_ptc_changed"] = ", ".join(f"{r['t']} ({r['ca']}/{r['n']} → {r['cb']}/{r['n']})"
                                          for r in hc if not r["ptc"])
    return v


# ---------------------------------------------------------------------------------------------- render
def render():
    text = TEMPLATE.read_text(encoding="utf-8")
    v = values()

    def sub(m):
        name, arg = m.group(1), m.group(2)
        if name == "v":
            if arg not in v:
                raise KeyError(f"template asks for unknown value {{{{v:{arg}}}}}")
            return v[arg]
        return TABLES[name](arg)

    out = re.sub(r"\{\{([A-Za-z_0-9]+)(?::([^}]+))?\}\}", sub, text)
    head = ("<!-- GENERATED by analysis/lineage.py from analysis/lineage_template.md and results/runs, "
            "results/bench. Do not edit by hand. -->\n")
    return head + out


if __name__ == "__main__":
    md = render()
    if "--stdout" in sys.argv:
        sys.stdout.reconfigure(encoding="utf-8")
        print(md)
    else:
        OUT.write_text(md, encoding="utf-8", newline="\n")
        print(f"wrote {OUT.relative_to(ROOT)}")
