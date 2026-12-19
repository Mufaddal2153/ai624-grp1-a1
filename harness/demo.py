#!/usr/bin/env python3
"""Live demo of the final stack (Task 8): one session, printed as it happens.

Launches llama-server itself (so the cold start is real: process start, model load from storage, system-prompt KV
restore, first prefill), runs one task, and prints every step: the tool calls and whether they are valid, how much
each tool output was compacted, and the latency split into prefill / decode / tool. Each turn ends with the
latency the user feels, and the session ends with its functional check, energy, peak memory and thermal state.
Every run is logged like a harness run (steps.jsonl, sessions.jsonl) under results/runs/demo-<task>_<time>/.

On the Pi (final stack S11 + H3 + H1 + H6 + H10; defaults below):
  python3 -m harness.demo --task demo_01 --power
  python3 -m harness.demo --free --power          # type your own requests (empty line ends the session)

On the laptop (Arc GPU) for a rehearsal:
  py -3 -m harness.demo --task demo_01 --server-bin external/llama-win-vulkan/llama-server.exe \
      --server-args "--cache-ram 0 -ngl 99 --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8"

Demo tasks (tasks/demo_tasks.jsonl, built by tasks/build_demo_tasks.py) are outside the trace set and frozen.
"""
import argparse
import json
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import bfcl
from .run import ROOT, SLOT_DIR, PowerLogger, SlotSnapshot, git_commit, read_temp, read_throttled, run_session
from .server import LlamaServer

FINAL_SERVER_ARGS = ("--cache-ram 0 -fa off -ctk q8_0 "
                     "--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8")

B, DIM, GRN, RED, YEL, CYA, RST = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[0m"


def s(ms):
    return f"{(ms or 0) / 1000:6.2f}s"


class Questions:
    """Task turns, printed as each one starts; with --free, read from the keyboard instead."""

    def __init__(self, turns=None):
        self.turns, self.free, self.n = turns, turns is None, 0
        self.on_turn_end = None

    def __iter__(self):
        while True:
            if self.n and self.on_turn_end:        # run_session asks for the next turn: the previous one is over
                self.on_turn_end(time.time() - self.turn_t0)
            if self.free:
                try:
                    text = input(f"\n{B}you>{RST} ").strip()
                except EOFError:
                    text = ""
                if not text:
                    return
                msgs = [{"role": "user", "content": text}]
            else:
                if self.n >= len(self.turns):
                    return
                msgs = self.turns[self.n]
                print(f"\n{B}[turn {self.n + 1}/{len(self.turns)}] user:{RST} {msgs[-1]['content']}")
            self.n += 1
            self.turn_t0 = time.time()
            yield msgs

    def __len__(self):
        return len(self.turns) if not self.free else self.n


class Printer:
    def __init__(self, questions):
        self.q, self.turn, self.acc = questions, None, None
        questions.on_turn_end = self.end_turn

    def end_turn(self, wall_s=None):
        """Turn latency as the user feels it (request shown -> final answer), split into its parts."""
        if self.acc:
            a, self.acc = self.acc, None
            wall = wall_s if wall_s is not None else time.time() - self.q.turn_t0
            print(f"   {B}turn latency {wall:6.2f}s{RST}  = prefill {s(a['prefill'])} + decode "
                  f"{s(a['decode'])} + tool {s(a['tool'])} + client/HTTP {s(wall * 1000 - a['prefill'] - a['decode'] - a['tool'])}"
                  f"   {DIM}({a['steps']} model requests){RST}")

    def __call__(self, r):
        if r["turn"] != self.turn or self.acc is None:
            self.turn, self.acc = r["turn"], {"prefill": 0, "decode": 0, "tool": 0, "steps": 0}
        a = self.acc
        a["prefill"] += r["prefill_ms"] or 0
        a["decode"] += r["decode_ms"] or 0
        a["tool"] += r["tool_ms"] or 0
        a["steps"] += 1
        tps = (r["generated"] or 0) / ((r["decode_ms"] or 1) / 1000)
        print(f"   {DIM}prefill {r['prompt_processed']:>5} new tok ({r['prompt_cached'] or 0:>5} cached) {s(r['prefill_ms'])} | "
              f"decode {r['generated']:>3} tok {s(r['decode_ms'])} ({tps:4.1f} tok/s) | tool {s(r['tool_ms'])} | "
              f"context {r['prompt_tokens']:>5} tok"
              f"{f' | {temp:.0f} °C' if (temp := read_temp()) else ''}{RST}")
        if r["kind"] == "answer":
            print(f"   {GRN}assistant:{RST} {r['output'].strip()}")
        for c, raw, shown in zip(r["calls"], r["tool_chars_raw"] or [None] * len(r["calls"]),
                                 r["tool_chars_shown"] or [None] * len(r["calls"])):
            args = ", ".join(f"{k}={v!r}" for k, v in (c["args"] or {}).items())
            mark = f"{GRN}valid{RST}" if c["valid"] else f"{RED}INVALID: {'; '.join(c['errors'])}{RST}"
            size = (f"output {raw:,} chars -> {shown:,} shown ({100 * (1 - shown / raw):.0f}% cut)"
                    if raw and shown is not None and shown < raw else f"output {raw or 0:,} chars")
            print(f"   {CYA}call{RST} {c['name']}({args})  [{mark}]  {DIM}{size}{RST}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", help="task id, e.g. demo_01 (tasks/demo_tasks.jsonl)")
    g.add_argument("--free", action="store_true", help="type requests live; empty line ends the session")
    ap.add_argument("--url", help="use an already running llama-server (no cold start measured)")
    ap.add_argument("--server-bin", default="llama.cpp/build/bin/llama-server")
    ap.add_argument("--model", default="models/Qwen3-1.7B-Q8_0.gguf")
    ap.add_argument("--server-args", default=FINAL_SERVER_ARGS)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--power", action="store_true", help="log power (Pi) and report energy for the session")
    ap.add_argument("--no-snapshot", action="store_true", help="skip H6 (prefill the system prompt instead)")
    a = ap.parse_args()

    # Final-stack client settings (S5b compaction, S10 answer cap, H3 string cap, H1 text dedup, H6 snapshot,
    # H10 continue a call that follows prose).
    cfg = argparse.Namespace(cache_prompt=True, append_prompt=True, compact_outputs=True, compact_lists=32,
                             answer_cap=48, cap_strings=160, dedup_text=True, dedup_calls=False,
                             cold_task_start=True, slot_snapshot=not a.no_snapshot, max_steps=20, n_predict=512,
                             cap_continue_anywhere=True, temperature=0.0, seed=624)
    bfcl.use_bfcl()
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    raw_schemas = bfcl.load_schemas()
    schemas, tools = {x["name"]: x for x in raw_schemas}, bfcl.to_openai_tools(raw_schemas)
    if a.task:
        task = bfcl.load_tasks(a.task)[0]
        questions = Questions(task["question"])
    else:
        from tasks.build_custom_tasks import BASE_TASK
        base = bfcl.load_tasks(BASE_TASK)[0]
        task = {"id": "demo_free", "question": None, "ground_truth": [], "initial_config": base["initial_config"],
                "involved_classes": ["MessageAPI", "TradingBot"]}
        questions = Questions()
    task = {**task, "question": questions}

    out = ROOT / "results/runs" / f"demo-{task['id']}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    attempt = time.strftime("%Y%m%d_%H%M%S")
    print(f"{B}== {task['id']}{RST}  {task.get('description', 'free-form requests')}")
    print(f"   {DIM}log: {out}{RST}")

    if a.url:
        srv = LlamaServer(a.url)
    else:
        extra = shlex.split(a.server_args)
        if cfg.slot_snapshot:
            SLOT_DIR.mkdir(parents=True, exist_ok=True)
            extra += ["--slot-save-path", str(SLOT_DIR)]
        print(f"   starting llama-server ({Path(a.model).name}, {a.threads} threads, ctx {a.ctx}) ...", flush=True)
        srv = LlamaServer.launch(a.server_bin, a.model, a.ctx, a.threads, a.port, extra, out / f"server_{attempt}.log")
        print(f"   model loaded, server ready in {srv.t_ready - srv.t_spawn:.1f}s")
    snapshot = None
    if cfg.slot_snapshot:
        snapshot = SlotSnapshot(srv, tools, a.server_args)
        i = snapshot.info
        how = (f"built now: {i['n_tokens']} tokens prefilled in {i['build_s']}s and saved" if i["built"] else
               f"restored {i['n_tokens']} tokens from disk in {(i['first_restore_ms'] or 0) / 1000:.2f}s")
        print(f"   system prompt + 30 tool schemas: {how}")
    power = PowerLogger(out) if a.power else None
    props = srv.props()
    manifest = {"attempt": attempt, "args": vars(a), "client": vars(cfg), "server_cmd": getattr(srv, "cmd", None),
                "server_ready_s": (srv.t_ready - srv.t_spawn) if srv.t_ready else None,
                "props": {k: props.get(k) for k in ("model_path", "build_info")}, "repo_commit": git_commit(ROOT),
                "llama_cpp_commit": git_commit(ROOT / "llama.cpp"), "host": platform.platform(),
                "slot_snapshot": snapshot.info if snapshot else None}
    (out / f"run_{attempt}.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    printer = Printer(questions)
    try:
        with open(out / "steps.jsonl", "a", encoding="utf-8") as steps_f:
            sess = run_session(task, srv, cfg, tools, schemas, GORILLA_TO_OPENAPI, steps_f, attempt,
                               srv.t_spawn, snapshot, on_step=printer)
        printer.end_turn()
        if power:
            sess["energy"] = power.energy(task["id"], sess["t_start"], sess["t_end"])
        (out / "sessions.jsonl").write_text(json.dumps(sess, default=str) + "\n", encoding="utf-8")
    finally:
        if power:
            power.stop()
        srv.stop()

    ok = sess["session_success"]
    verdict = (f"{GRN}SUCCESS{RST}" if ok else f"{RED}FAILED{RST}" if ok is False else f"{YEL}not scored (free){RST}")
    print(f"\n{B}== session {verdict}{B}{RST}  {sess.get('functional_check_reason') or ''}")
    if sess["per_turn_correct"]:
        print(f"   per-turn correct: {' '.join('✓' if x else '✗' for x in sess['per_turn_correct'] if x is not None)}")
    print(f"   wall {sess['wall_s']:.1f}s = prefill {s(sess['prefill_ms'])} + decode {s(sess['decode_ms'])} + "
          f"tool {s(sess['tool_ms'])} + client/other")
    print(f"   time to first call: cold {sess['cold_time_to_first_call_s']}s (process start -> first call), "
          f"warm {sess['warm_time_to_first_call_s']}s")
    print(f"   calls {sess['valid_calls']}/{sess['calls']} valid | prompt tokens processed {sess['prompt_processed']:,.0f}, "
          f"cached {sess['prompt_cached']:,.0f} | final context {sess['final_context_tokens']} tokens")
    e = sess.get("energy") or {}
    rss = sess["peak_rss_kb"]
    print(f"   energy {e.get('energy_j', 'n/a')} J, mean {e.get('mean_w', 'n/a')} W | peak RSS "
          f"{f'{rss / 2**20:.2f} GiB' if rss else 'n/a'} | temp {sess['temp_start_c']} -> {read_temp()} °C | "
          f"throttled {read_throttled()}")


if __name__ == "__main__":
    main()
