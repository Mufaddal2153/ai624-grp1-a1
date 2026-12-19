#!/usr/bin/env python3
"""Run BFCL tasks through llama-server and log per-step and per-session metrics.

Baseline (stateless, no prompt caching), launching the server itself so cold start is measured:
  python3 -m harness.run --split test --tag baseline-bf16 --power \
      --server-bin llama.cpp/build/bin/llama-server --model models/Qwen3-1.7B-BF16.gguf \
      --ctx 16384 --server-args "--cache-ram 0"

Against an already running server (development):
  python -m harness.run --split multi_turn_long_context_101 --url http://127.0.0.1:8080

Persistent server with prompt caching and append-only prompts (cached prefix stays byte-identical):
  python3 -m harness.run --split test --tag f16-cache-append --power --cache-prompt --append-prompt \
      --server-bin llama.cpp/build/bin/llama-server --model models/Qwen3-1.7B-F16.gguf \
      --ctx 16384 --server-args "--cache-ram 0"

Tool-output compaction (S5a numbers; S5b adds the list cap; see harness/compact.py):
  python -m harness.run --split dev --url http://127.0.0.1:8080 --cache-prompt --append-prompt --compact-outputs
  python -m harness.run --split dev --url http://127.0.0.1:8080 --cache-prompt --append-prompt --compact-outputs \
      --compact-lists 32

Output (results/runs/<tag>_<timestamp>/, or --out DIR to resume a run):
  run.json        settings, server command, /props, git commits
  steps.jsonl     one line per model request (= one step): tokens, prefill/decode/tool ms, calls, validity
  sessions.jsonl  one line per task: success, per-turn accuracy, totals, time to first call, memory, energy
  server.log      llama-server output (when launched by the harness)
Re-running with --out on an existing directory skips tasks already in sessions.jsonl (power-cut resume).
"""
import argparse
import json
import platform
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import bfcl
from .compact import compact
from .outfilter import OutputFilter
from .server import LlamaServer, ServerError
from .validity import parse_reply

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # so tasks.custom_checks imports from any working directory


def read_temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return None


def read_throttled():
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip().split("=")[-1]
    except OSError:
        return None


def git_commit(path):
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


class PowerLogger:
    def __init__(self, out_dir):
        self.path = out_dir / "power.jsonl"
        self.script = ROOT / "pi/power_logger.py"
        self.proc = subprocess.Popen([sys.executable, str(self.script), "log", "--out", str(self.path),
                                      "--interval", "0.2"])
        time.sleep(2)

    def energy(self, label, t0, t1):
        r = subprocess.run([sys.executable, str(self.script), "integrate", str(self.path), "--label", label,
                            "--start", str(t0), "--end", str(t1)], capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
        return json.loads(lines[-1]) if lines else {"error": r.stderr.strip()[-300:]}

    def stop(self):
        self.proc.terminate()
        self.proc.wait(10)


def splice_prompt(rendered, prev_prompt, prev_out):
    """Append-only prompt: prev_prompt + prev_out + the new tail of `rendered`.

    Why: with enable_thinking=False the Qwen3 template ends the generation prompt with an empty
    "<think>\\n\\n</think>\\n\\n" block, but drops that block when the same assistant turn is re-rendered
    as history. A full re-render therefore diverges from the cached prefix at the last assistant turn
    and llama-server re-prefills that turn plus everything after it on every step (measured on the Pi in
    f16-cache_p2: 1,139 re-prefilled reply tokens = 12% of all 9,833 processed, 31% excluding the two
    cold first steps).

    The tail is everything the template renders after our previous output (its end-of-turn token,
    the tool responses / next user message, and the new generation prompt), so the text the model
    sees for new content is exactly what the template produces. The only difference from a full
    render is that earlier assistant turns keep their empty think block.
    Returns None when the previous output cannot be located (caller falls back to the full render).
    """
    if prev_prompt is None or not prev_out:
        return None
    # The re-rendered history before our output is prev_prompt minus one 19-char think block per earlier
    # assistant turn (prev_prompt is itself spliced, so it keeps all of them; the render keeps none).
    # So our output starts at or before len(prev_prompt) in `rendered`: take the last occurrence that
    # starts there and is followed by the end-of-turn token (rejects matches inside history or tool text).
    think = "<think>\n\n</think>\n\n"
    start = len(prev_prompt) - prev_prompt.count(think) * len(think)    # exact when every block was dropped
    if start >= 0 and rendered.startswith(prev_out + "<|im_end|>", start):
        return prev_prompt + rendered[start:]
    end = len(prev_prompt) + len(prev_out)
    while True:
        start = rendered.rfind(prev_out, 0, end)
        if start < 0:
            return None
        tail = rendered[start + len(prev_out):]
        if tail.startswith("<|im_end|>"):
            return prev_prompt + prev_out + tail
        end = start + len(prev_out) - 1


SLOT_DIR = ROOT / "cache/slots"        # --slot-save-path of servers the harness launches (gitignored)


class SlotSnapshot:
    """H6: the KV cache of the system prompt (30 tool schemas, ~3k tokens), saved to disk once and restored into
    slot 0 at the start of every task, so a task's first request only prefills its user turn.

    The prefix is the rendered prompt up to the first user message; every task's prompt starts with it (checked per
    task). The file name hashes the prefix, the model and the server args, so a changed template, tool set, model or
    KV type never restores a stale cache. The file persists across processes: a cold start (fresh server) restores
    it from storage instead of prefilling the schemas. Restoring the same snapshot at every task start keeps tasks
    independent of their order, like --cold-task-start."""

    def __init__(self, srv, tools, server_args):
        import hashlib
        probe = srv.render([{"role": "user", "content": "x"}], tools, {"enable_thinking": False})
        self.prefix = probe[:probe.index("<|im_start|>user")]
        props = srv.props()
        key = "\n".join([str(props.get("model_path")), str(props.get("build_info")), server_args, self.prefix])
        self.filename = f"sys_{hashlib.sha1(key.encode()).hexdigest()[:12]}.bin"
        self.srv = srv
        self.info = {"filename": self.filename, "prefix_chars": len(self.prefix)}
        t0 = time.time()
        try:
            r = self.restore()
            self.info.update(built=False, first_restore_ms=r["restore_ms"], n_tokens=r["n_restored"])
        except ServerError:
            # No file yet (or written by another build): prefill the prefix once and save it.
            resp = srv.complete(self.prefix, n_predict=1, temperature=0.0, cache_prompt=True, id_slot=0)
            saved = srv.post("/slots/0?action=save", {"filename": self.filename})
            self.info.update(built=True, build_s=round(time.time() - t0, 2), n_tokens=saved.get("n_saved"),
                             prefill_ms=resp.get("timings", {}).get("prompt_ms"), save_ms=saved.get("timings", {}).get("save_ms"))

    def restore(self):
        r = self.srv.post("/slots/0?action=restore", {"filename": self.filename})
        return {"n_restored": r.get("n_restored"), "restore_ms": r.get("timings", {}).get("restore_ms")}


def complete_step(srv, prompt, cfg, cache_prompt):
    """One model request. With --answer-cap N the request asks for N tokens; a tool call cut at N is continued
    (prompt + output, up to n_predict in total), prose stops at N. Every call output starts with <tool_call>
    (S8: 88 of 88), so the first tokens tell the two apart. Timings of the two requests are summed.
    H10 (--cap-continue-anywhere): also continue when prose comes first and a <tool_call> starts later in the
    capped output (otherwise that call is cut, invalid, and the model tends to retry it to the step limit)."""
    cap = getattr(cfg, "answer_cap", None)
    first = srv.complete(prompt, n_predict=cap or cfg.n_predict, temperature=cfg.temperature, seed=cfg.seed,
                         cache_prompt=cache_prompt, id_slot=0)
    text = first.get("content", "")
    is_call = ("<tool_call>" in text if getattr(cfg, "cap_continue_anywhere", False)
               else text.lstrip().startswith("<tool_call>"))
    if not cap or first.get("stop_type") != "limit" or not is_call:
        return first
    rest = srv.complete(prompt + text, n_predict=cfg.n_predict - cap, temperature=cfg.temperature, seed=cfg.seed,
                        cache_prompt=True, id_slot=0)
    t1, t2 = first.get("timings", {}), rest.get("timings", {})
    timings = {k: (t1.get(k) or 0) + (t2.get(k) or 0) for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")}
    timings["cache_n"] = t1.get("cache_n")
    return {**rest, "content": text + rest.get("content", ""), "tokens_evaluated": first.get("tokens_evaluated"),
            "timings": timings, "continued": True}


def run_session(task, srv, cfg, tools, schemas, mapping, steps_f, attempt, cold_from, snapshot=None, on_step=None):
    # BFCL turns this key into a Python variable name, so it must not start with a digit.
    key = re.sub(r"\W", "_", f"s{attempt}_{task['id']}")
    backend = bfcl.Backend(task, key)
    messages, model_calls = [], []
    n_steps = n_calls = n_valid = step_limit_hits = 0
    totals = {"prompt_tokens": 0, "prompt_processed": 0, "prompt_cached": 0, "generated": 0,
              "prefill_ms": 0.0, "decode_ms": 0.0, "tool_ms": 0.0, "render_ms": 0.0}
    error = None
    prev_prompt = prev_out = None
    ofilt = OutputFilter(getattr(cfg, "dedup_calls", False), getattr(cfg, "dedup_text", False),
                         getattr(cfg, "cap_strings", None))
    srv.reset_peak_rss()
    t_start, temp_start, first_call_t = time.time(), read_temp(), None
    restored = snapshot.restore() if snapshot else None     # inside the session clock: it is part of the real cost

    for turn, user_msgs in enumerate(task["question"]):
        messages += user_msgs
        turn_calls = []
        for step in range(cfg.max_steps):
            t0 = time.time()
            prompt = srv.render(messages, tools, {"enable_thinking": False})
            prompt_mode = "rendered"
            if cfg.append_prompt:
                spliced = splice_prompt(prompt, prev_prompt, prev_out)
                if spliced is not None:
                    prompt, prompt_mode = spliced, "spliced"
                elif prev_prompt is not None:
                    prompt_mode = "rendered_fallback"     # output not found in the render: full render, cache miss
            t_rendered = time.time()
            # Does this prompt extend the previous prompt + output unchanged? (needed for prompt caching)
            prefix_ok = diverge_at = None
            if prev_prompt is not None:
                expected = prev_prompt + prev_out
                prefix_ok = prompt.startswith(expected)
                if not prefix_ok:
                    diverge_at = next((i for i, (a, b) in enumerate(zip(prompt, expected)) if a != b),
                                      min(len(prompt), len(expected)))
            try:
                # --cold-task-start: the task's first request reuses nothing from the previous task, so a task's
                # output does not depend on which task ran before it (task order, sharding, resume).
                # With a slot snapshot the first request reuses only the restored system prompt, which is the same
                # for every task, so order independence holds and the cache stays on.
                cold = getattr(cfg, "cold_task_start", False) and prev_prompt is None and not snapshot
                resp = complete_step(srv, prompt, cfg, cache_prompt=cfg.cache_prompt and not cold)
            except ServerError as e:
                error = "context_overflow" if e.context_overflow else f"server_error: {e}"
                break
            t1 = time.time()
            text, tm = resp.get("content", ""), resp.get("timings", {})
            calls, kind = parse_reply(text, schemas, mapping)
            if kind == "calls" and first_call_t is None:
                first_call_t = t1

            valid = [bfcl.call_string(c["name"], c["args"]) for c in calls if c["valid"]]
            t_tool = time.time()
            results = iter(backend.run(valid) if valid else [])
            tool_ms = (time.time() - t_tool) * 1000

            messages.append({"role": "assistant", "content": text})
            tool_outputs, chars_raw, chars_shown, filtered = [], [], [], []
            for c in calls:
                content = next(results) if c["valid"] else "Error: invalid tool call: " + "; ".join(c["errors"])
                shown = (compact(content, getattr(cfg, "compact_lists", None))
                         if getattr(cfg, "compact_outputs", False) else content)
                tags = []
                if ofilt.active:
                    shown, tags = ofilt.apply(c["name"] if c["valid"] else None, c["args"], content, shown,
                                              f"turn {turn + 1}, step {step + 1}")
                filtered.append(tags)
                messages.append({"role": "tool", "content": shown})
                tool_outputs.append(content)            # raw output: what the backend returned
                chars_raw.append(len(content))
                chars_shown.append(len(shown))          # what the model saw
            if valid:
                turn_calls.append(valid)

            rec = {"attempt": attempt, "task": task["id"], "turn": turn, "step": step, "kind": kind,
                   "prompt_tokens": resp.get("tokens_evaluated"), "prompt_processed": tm.get("prompt_n"),
                   "prompt_cached": tm.get("cache_n"), "generated": tm.get("predicted_n"),
                   "prefill_ms": tm.get("prompt_ms"), "decode_ms": tm.get("predicted_ms"),
                   "render_ms": round((t_rendered - t0) * 1000, 2), "tool_ms": round(tool_ms, 2),
                   "latency_ms": round((t1 - t0) * 1000, 2), "prompt_mode": prompt_mode,
                   "prefix_identical": prefix_ok,
                   "prefix_diverge_at": diverge_at, "prefix_diverge_text": (prompt[diverge_at:diverge_at + 60]
                                                                          if diverge_at is not None else None),
                   "tool_outputs": tool_outputs, "tool_chars_raw": chars_raw, "tool_chars_shown": chars_shown,
                   "filtered": filtered,
                   "stop_type": resp.get("stop_type"), "truncated": resp.get("truncated"),
                   "continued": resp.get("continued", False),
                   "calls": [{"name": c["name"], "args": c["args"], "valid": c["valid"], "errors": c["errors"]}
                             for c in calls],
                   "output": text, "t_start": t0, "t_end": t1}
            if snapshot and prev_prompt is None:
                rec["snapshot_prefix_ok"] = prompt.startswith(snapshot.prefix)
            steps_f.write(json.dumps(rec) + "\n")
            steps_f.flush()
            if on_step:
                on_step(rec)

            n_steps += 1
            n_calls += len(calls)
            n_valid += sum(c["valid"] for c in calls)
            for k_tot, k_rec in [("prompt_tokens", "prompt_tokens"), ("prompt_processed", "prompt_processed"),
                                 ("prompt_cached", "prompt_cached"), ("generated", "generated"),
                                 ("prefill_ms", "prefill_ms"), ("decode_ms", "decode_ms"),
                                 ("tool_ms", "tool_ms"), ("render_ms", "render_ms")]:
                totals[k_tot] += rec[k_rec] or 0
            prev_prompt, prev_out = prompt, text
            if kind == "answer":
                break
        else:
            step_limit_hits += 1
        model_calls.append(turn_calls)
        if error:
            break

    t_end = time.time()
    if task.get("ground_truth"):
        scored = bfcl.score(task, model_calls, key)
    else:                                       # free-form demo request: no answer key to score against
        scored = {"session_success": None, "official_error_type": None, "per_turn_correct": []}
    graded = [x for x in scored["per_turn_correct"] if x is not None]
    # Custom tasks: session success = their functional check on the final backend state (any correct route
    # passes). BFCL tasks: BFCL's official checker. Both results are kept for custom tasks.
    check_passed = check_reason = None
    if task.get("check"):
        from tasks.custom_checks import CHECKS
        check_passed, check_reason = CHECKS[task["check"]](backend.final_instances())
    success = (check_passed if task.get("check") else scored["session_success"])
    success = success and error is None if success is not None else None
    return {
        "attempt": attempt, "task": task["id"], "involved_classes": task["involved_classes"],
        "custom": bool(task.get("check")), "early_detail": task.get("early_detail"),
        "session_success": success, "bfcl_checker_success": scored["session_success"],
        "functional_check": check_passed, "functional_check_reason": check_reason,
        "official_error_type": scored["official_error_type"], "error": error,
        "per_turn_correct": scored["per_turn_correct"],
        "per_turn_accuracy": round(sum(graded) / len(graded), 4) if graded else None,
        "turns": len(task["question"]), "turns_reached": len(model_calls), "steps": n_steps,
        "calls": n_calls, "valid_calls": n_valid, "call_validity": round(n_valid / n_calls, 4) if n_calls else None,
        "step_limit_hits": step_limit_hits, **{k: round(v, 2) for k, v in totals.items()},
        "final_context_tokens": rec["prompt_tokens"] if n_steps else None,
        "wall_s": round(t_end - t_start, 2),
        "warm_time_to_first_call_s": round(first_call_t - t_start, 2) if first_call_t else None,
        "cold_time_to_first_call_s": round(first_call_t - cold_from, 2) if (first_call_t and cold_from) else None,
        "peak_rss_kb": srv.peak_rss_kb(), "temp_start_c": temp_start, "temp_end_c": read_temp(),
        "throttled": read_throttled(), "t_start": t_start, "t_end": t_end,
        "snapshot_restore": restored,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", help="dev, test, or comma-separated task ids")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", type=Path, help="output directory (existing one = resume)")
    ap.add_argument("--url", help="use an already running llama-server")
    ap.add_argument("--server-bin", help="launch this llama-server binary")
    ap.add_argument("--model")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--server-args", default="", help='extra llama-server args, e.g. "--cache-ram 0"')
    ap.add_argument("--cache-prompt", action="store_true", help="reuse cached prefix (off = stateless baseline)")
    ap.add_argument("--append-prompt", action="store_true",
                    help="build each prompt by appending to the previous prompt+output instead of re-rendering the "
                         "whole history (keeps the cached prefix byte-identical; see splice_prompt)")
    ap.add_argument("--compact-outputs", action="store_true",
                    help="S5a: show the model compacted tool outputs (numeric lists > 8 -> summary; harness/compact.py)")
    ap.add_argument("--compact-lists", type=int, metavar="N",
                    help="S5b (with --compact-outputs): also cap any other list at N items (first N-3, marker, last 3)")
    ap.add_argument("--dedup-calls", action="store_true",
                    help="H2: identical call with identical output -> one-line note pointing at the earlier step")
    ap.add_argument("--dedup-text", action="store_true",
                    help="H1: long string already shown in this task -> one-line reference (harness/outfilter.py)")
    ap.add_argument("--cap-strings", type=int, metavar="N", help="H3: cut strings longer than N characters")
    ap.add_argument("--slot-snapshot", action="store_true",
                    help="H6: restore the system prompt's KV cache from disk at each task start (server needs "
                         "--slot-save-path; added automatically when the harness launches the server)")
    ap.add_argument("--cold-task-start", action="store_true",
                    help="no prompt-cache reuse across tasks: each task's first request is processed from scratch")
    ap.add_argument("--max-steps", type=int, default=20, help="model requests per user turn (BFCL uses 20)")
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--answer-cap", type=int, metavar="N",
                    help="ask for N tokens per step; continue tool calls cut at N, end prose at N (S10)")
    ap.add_argument("--cap-continue-anywhere", action="store_true",
                    help="H10 (with --answer-cap): continue a capped output if <tool_call> appears anywhere in it, "
                         "not only at the start")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=624)
    ap.add_argument("--power", action="store_true", help="run pi/power_logger.py and report energy per session")
    ap.add_argument("--bfcl", type=Path, help="BFCL checkout (default external/gorilla/...)")
    cfg = ap.parse_args()
    if cfg.compact_lists and not cfg.compact_outputs:
        ap.error("--compact-lists needs --compact-outputs")
    if not cfg.url and not (cfg.server_bin and cfg.model):
        ap.error("give --url, or --server-bin and --model")
    if cfg.slot_snapshot and not cfg.cache_prompt:
        ap.error("--slot-snapshot needs --cache-prompt")

    bfcl.use_bfcl(cfg.bfcl)
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    tasks = bfcl.load_tasks(cfg.split, cfg.bfcl)
    raw_schemas = bfcl.load_schemas()
    schemas = {s["name"]: s for s in raw_schemas}
    tools = bfcl.to_openai_tools(raw_schemas)

    out = cfg.out or ROOT / "results/runs" / f"{cfg.tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    sessions_path = out / "sessions.jsonl"
    done = set()
    if sessions_path.exists():
        done = {json.loads(l)["task"] for l in sessions_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [t for t in tasks if t["id"] not in done]
    print(f"== {out}\n   {len(tasks)} tasks, {len(done)} already done, {len(todo)} to run")
    if not todo:
        return

    attempt = time.strftime("%Y%m%d_%H%M%S")
    if cfg.url:
        srv = LlamaServer(cfg.url)
    else:
        if platform.system() == "Linux" and (ROOT / "pi/check_setup.py").exists():
            subprocess.run([sys.executable, str(ROOT / "pi/check_setup.py"), "--json", str(out / f"env_{attempt}.json"),
                            "--models-dir", str(Path(cfg.model).parent), "--llama-dir", str(ROOT / "llama.cpp"),
                            "--fix-governor"])
        extra = shlex.split(cfg.server_args)
        if cfg.slot_snapshot and "--slot-save-path" not in extra:
            SLOT_DIR.mkdir(parents=True, exist_ok=True)
            extra += ["--slot-save-path", str(SLOT_DIR)]
        srv = LlamaServer.launch(cfg.server_bin, cfg.model, cfg.ctx, cfg.threads, cfg.port,
                                 extra, out / f"server_{attempt}.log")
        print(f"   server ready in {srv.t_ready - srv.t_spawn:.1f}s")
    power = PowerLogger(out) if cfg.power else None
    snapshot = None
    if cfg.slot_snapshot:
        snapshot = SlotSnapshot(srv, tools, cfg.server_args)
        print(f"   slot snapshot {snapshot.info}")

    props = srv.props()
    manifest = {"attempt": attempt, "args": {k: str(v) for k, v in vars(cfg).items()},
                "server_cmd": getattr(srv, "cmd", None), "server_ready_s": (srv.t_ready - srv.t_spawn) if srv.t_ready else None,
                "props": {k: props.get(k) for k in ("model_path", "build_info", "default_generation_settings",
                                                     "total_slots", "chat_template")},
                "repo_commit": git_commit(ROOT), "llama_cpp_commit": git_commit(ROOT / "llama.cpp"),
                "bfcl_commit": git_commit(bfcl.use_bfcl(cfg.bfcl)), "host": platform.platform(), "tasks": [t["id"] for t in todo],
                "slot_snapshot": snapshot.info if snapshot else None}
    with open(out / f"run_{attempt}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    cold_from = srv.t_spawn            # only the first session of a freshly launched server is "cold"
    try:
        with open(out / "steps.jsonl", "a", encoding="utf-8") as steps_f, \
             open(sessions_path, "a", encoding="utf-8") as sess_f:
            for i, task in enumerate(todo):
                print(f"-- [{i + 1}/{len(todo)}] {task['id']} ({len(task['question'])} turns)", flush=True)
                s = run_session(task, srv, cfg, tools, schemas, GORILLA_TO_OPENAPI, steps_f, attempt, cold_from, snapshot)
                cold_from = None
                if power:
                    s["energy"] = power.energy(task["id"], s["t_start"], s["t_end"])
                sess_f.write(json.dumps(s) + "\n")
                sess_f.flush()
                print(f"   success={s['session_success']} per_turn={s['per_turn_accuracy']} validity={s['call_validity']} "
                      f"steps={s['steps']} ctx={s['final_context_tokens']} wall={s['wall_s']}s error={s['error']}", flush=True)
    finally:
        if power:
            power.stop()
        srv.stop()


if __name__ == "__main__":
    main()
