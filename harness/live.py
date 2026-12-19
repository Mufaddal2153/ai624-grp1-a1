#!/usr/bin/env python3
"""Live demo event stream for the web dashboard (dashboard/live_server.py).

Same session as harness/demo.py (final stack S11 + H3 + H1 + H6 + H10, same client settings), but instead of printing it
writes one JSON event per line to stdout, prefixed with "@@EV ", so the dashboard can draw it while it happens:

  hello      task, answer key, config, memory constants (n_ctx, KV bytes/token, model file size, RAM)
  phase      server start, model loaded, system-prompt snapshot restored
  turn       a user turn starts
  request    a model request starts: the prompt split into the part already in the KV cache and the new part
  progress   prompt processing progress (llama-server return_progress)
  token      decoded text as it streams
  step       the request finished: harness step record + calls checked against the answer key
  telemetry  ~1 Hz: system memory, llama-server RSS, PMIC power, energy since session start, temperature, throttling
  session    the session summary (same dict as sessions.jsonl)
  error / bye

Differences from harness/demo.py: requests stream (stream=true, return_progress=true) so tokens and prefill progress
can be shown; the text and timings returned are the same fields the non-streaming request returns. Everything is
also logged like a harness run (steps.jsonl, sessions.jsonl, events.jsonl) under results/runs/live-<task>_<time>/.

On the Pi:     python3 -u -m harness.live --task demo_01 --power
Free requests: python3 -u -m harness.live --free --power     (one request per stdin line; empty line ends)
"""
import argparse
import json
import os
import platform
import shlex
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import bfcl
from .run import ROOT, SLOT_DIR, PowerLogger, SlotSnapshot, git_commit, read_temp, read_throttled, run_session
from .server import LlamaServer, ServerError

FINAL_SERVER_ARGS = ("--cache-ram 0 -fa off -ctk q8_0 "
                     "--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8")
# Qwen3-1.7B: 28 layers x 8 KV heads x 128 dims. Bytes per element of K and V by cache type (q8_0 = 34 B / 32).
QWEN3_17B_KV_ELEMS = 28 * 8 * 128
CACHE_TYPE_BYTES = {"f16": 2.0, "bf16": 2.0, "f32": 4.0, "q8_0": 34 / 32, "q4_0": 18 / 32, "q4_1": 20 / 32,
                    "q5_0": 22 / 32, "q5_1": 24 / 32}

_out_lock = threading.Lock()
_events_f = None
_stdout_broken = False


def emit(_ev, /, **data):
    """One event: to events.jsonl and, prefixed with '@@EV ', to stdout (read by dashboard/live_server.py)."""
    global _stdout_broken
    ev = {"ev": _ev, "t": time.time(), **data}
    line = json.dumps(ev, default=str, ensure_ascii=False)
    with _out_lock:
        if _events_f:
            _events_f.write(line + "\n")
            _events_f.flush()
        if _stdout_broken:
            return
        try:
            sys.stdout.write("@@EV " + line + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, OSError):
            _stdout_broken = True                  # dashboard went away: end the session (main thread only)
            if threading.current_thread() is threading.main_thread():
                raise SystemExit(3)


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i, step = 0, 4096
    while i + step <= n and a[i:i + step] == b[i:i + step]:      # fast path in big blocks
        i += step
    while i < n and a[i] == b[i]:
        i += 1
    return i


class StreamingServer(LlamaServer):
    """LlamaServer whose complete() streams, reporting prefill progress and decoded text as events.

    It also tracks the text that is in the KV cache (the last prompt + its output), so each request can be shown
    as cached part + new part. That split is by characters, for display; the token counts come from the server."""

    in_cache = ""           # text currently in slot 0's KV cache
    snapshot_prefix = ""    # H6 system prompt (restored from disk at session start)

    def post(self, path, body):
        if path.startswith("/slots/0?action=restore"):
            self.in_cache = self.snapshot_prefix
        return super().post(path, body)

    def complete(self, prompt, **params):
        cached = common_prefix_len(prompt, self.in_cache) if params.get("cache_prompt") else 0
        snap = len(self.snapshot_prefix) if self.snapshot_prefix and prompt.startswith(self.snapshot_prefix) else 0
        emit("request", chars_total=len(prompt), chars_cached=cached, snapshot_chars=min(snap, cached),
             cached_tail=prompt[max(0, cached - 1500):cached], new_text=prompt[cached:],
             n_predict=params.get("n_predict"), continuation=cached == len(prompt) > 0)
        body = {"prompt": prompt, "stream": True, "return_progress": True, **params}
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        text, final, last_prog = [], None, 0.0
        try:
            with urllib.request.urlopen(req, timeout=24 * 3600) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    if "error" in chunk:
                        raise ServerError(500, json.dumps(chunk["error"]))
                    if chunk.get("prompt_progress"):
                        p = chunk["prompt_progress"]
                        now = time.time()
                        if now - last_prog > 0.25 or p.get("processed", 0) + p.get("cache", 0) >= p.get("total", 0):
                            emit("progress", **p)
                            last_prog = now
                    if chunk.get("stop"):
                        final = chunk
                        break
                    if chunk.get("content"):
                        text.append(chunk["content"])
                        emit("token", text=chunk["content"], n=chunk.get("tokens_predicted"))
        except urllib.error.HTTPError as e:
            raise ServerError(e.code, e.read().decode(errors="replace")) from None
        streamed = "".join(text)
        final = final or {}
        tail = final.get("content") or ""
        content = tail if (tail and tail.startswith(streamed)) else streamed + tail
        self.in_cache = prompt + content
        return {**final, "content": content}


class Questions:
    """Task turns (emitting a `turn` event as each starts); with --free, read one request per stdin line."""

    def __init__(self, turns=None):
        self.turns, self.free, self.n = turns, turns is None, 0

    def __iter__(self):
        while True:
            if self.free:
                emit("await_input")
                line = sys.stdin.readline()
                text = line.strip()
                if not text:
                    return
                msgs = [{"role": "user", "content": text}]
            else:
                if self.n >= len(self.turns):
                    return
                msgs = self.turns[self.n]
            emit("turn", turn=self.n, user=msgs[-1]["content"])
            self.n += 1
            yield msgs

    def __len__(self):
        return len(self.turns) if not self.free else self.n


def key_match(call, gt_calls, schemas):
    """Live check of one call against this turn's answer key: 'match' (same tool and arguments), 'tool' (same
    tool, different arguments), 'miss' (tool not in the key for this turn), None (no key). The official per-turn
    verdict (state + response checker) comes with the session event."""
    if gt_calls is None:
        return None
    if not call.get("valid"):
        return "miss"
    tools_in_key = []
    for g in gt_calls:
        try:
            name, args = bfcl.parse_call(g, schemas)
        except Exception:  # noqa: BLE001
            continue
        tools_in_key.append(name)
        if name == call["name"] and _args_equal(args, call["args"] or {}):
            return "match"
    return "tool" if call["name"] in tools_in_key else "miss"


def _args_equal(a, b):
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if abs(float(x) - float(y)) > 1e-6:
                return False
        elif isinstance(x, str) and isinstance(y, str):
            if x.strip() != y.strip():
                return False
        elif x != y:
            return False
    return True


class Telemetry(threading.Thread):
    """~1 Hz: memory from /proc (cheap reads), power by tailing the power logger's own file (no extra vcgencmd)."""

    def __init__(self, srv, power_path, every=1.0):
        super().__init__(daemon=True)
        self.srv, self.power_path, self.every = srv, power_path, every
        self.stop_ev = threading.Event()
        self.session_t0 = None
        self.energy_j, self.last_sample, self.pos = 0.0, None, 0
        self.peak_rss_kb = 0

    def start_session(self):
        self.session_t0, self.energy_j = time.time(), 0.0

    def _meminfo(self):
        try:
            d = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    d[k] = int(v.split()[0])
            return d["MemTotal"], d["MemAvailable"]
        except (OSError, KeyError, ValueError):
            return None, None

    def _rss_kb(self):
        """(total, anonymous, file-backed) resident kB of llama-server. File-backed = the mmapped weights."""
        if not self.srv.proc:
            return None, None, None
        try:
            d = {}
            with open(f"/proc/{self.srv.proc.pid}/status") as f:
                for line in f:
                    if line.startswith(("VmRSS:", "RssAnon:", "RssFile:")):
                        d[line.split(":")[0]] = int(line.split()[1])
            return d.get("VmRSS"), d.get("RssAnon"), d.get("RssFile")
        except OSError:
            pass
        try:                                         # laptop rehearsal (Windows)
            import psutil
            return psutil.Process(self.srv.proc.pid).memory_info().rss // 1024, None, None
        except Exception:  # noqa: BLE001
            return None, None, None

    def _power(self):
        """New power samples since last read; integrates energy (trapezoid) after session start."""
        if not self.power_path or not self.power_path.exists():
            return None
        try:
            with open(self.power_path, encoding="utf-8") as f:
                f.seek(self.pos)
                chunk = f.read()
                # keep a partial last line for next time
                cut = chunk.rfind("\n") + 1
                self.pos += len(chunk[:cut].encode("utf-8"))
                lines = chunk[:cut].splitlines()
        except OSError:
            return None
        for line in lines:
            try:
                s = json.loads(line)
            except ValueError:
                continue
            prev, self.last_sample = self.last_sample, s
            if prev and self.session_t0 and s["t"] > self.session_t0:
                t0 = max(prev["t"], self.session_t0)
                self.energy_j += (prev["p_w"] + s["p_w"]) / 2 * (s["t"] - t0)
        return self.last_sample

    def run(self):
        while not self.stop_ev.is_set():
            total, avail = self._meminfo()
            if total is None:
                try:
                    import psutil
                    vm = psutil.virtual_memory()
                    total, avail = vm.total // 1024, vm.available // 1024
                except Exception:  # noqa: BLE001
                    pass
            rss, anon, filebacked = self._rss_kb()
            if rss:
                self.peak_rss_kb = max(self.peak_rss_kb, rss)
            p = self._power()
            emit("telemetry", mem_total_kb=total, mem_avail_kb=avail, server_rss_kb=rss, server_anon_kb=anon, server_file_kb=filebacked, peak_rss_kb=self.peak_rss_kb,
                 power_w=p and p.get("p_w"), ext5v_v=p and p.get("ext5v_v"),
                 temp_c=(p and p.get("temp_c")) or read_temp(), throttled=p.get("throttled") if p else None,
                 energy_j=round(self.energy_j, 2) if self.session_t0 else None)
            self.stop_ev.wait(self.every)


def main():
    global _events_f
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", help="task id, e.g. demo_01 (tasks/demo_tasks.jsonl) or a test-split task id")
    g.add_argument("--free", action="store_true", help="requests from stdin, one per line; empty line ends")
    ap.add_argument("--url", help="use an already running llama-server (no cold start measured)")
    ap.add_argument("--server-bin", default="llama.cpp/build/bin/llama-server")
    ap.add_argument("--model", default="models/Qwen3-1.7B-Q8_0.gguf")
    ap.add_argument("--server-args", default=FINAL_SERVER_ARGS)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--power", action="store_true", help="log PMIC power (Pi) and report energy")
    ap.add_argument("--no-snapshot", action="store_true", help="skip H6 (prefill the system prompt instead)")
    a = ap.parse_args()

    def on_signal(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, on_signal)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, on_signal)

    cfg = argparse.Namespace(cache_prompt=True, append_prompt=True, compact_outputs=True, compact_lists=32,
                             answer_cap=48, cap_strings=160, dedup_text=True, dedup_calls=False,
                             cold_task_start=True, slot_snapshot=not a.no_snapshot, max_steps=20, n_predict=512,
                             cap_continue_anywhere=True, temperature=0.0, seed=624)   # H10, as in harness/demo.py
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
        task = {"id": "free", "question": None, "ground_truth": [], "initial_config": base["initial_config"],
                "involved_classes": ["MessageAPI", "TradingBot"], "description": "free-form requests"}
        questions = Questions()
    gt = task.get("ground_truth") or []
    turns_text = [t[-1]["content"] for t in task["question"]] if task["question"] else []

    attempt = time.strftime("%Y%m%d_%H%M%S")
    out = ROOT / "results/runs" / f"live-{task['id']}_{attempt}"
    out.mkdir(parents=True, exist_ok=True)
    _events_f = open(out / "events.jsonl", "w", encoding="utf-8")

    extra = shlex.split(a.server_args)
    ctk = extra[extra.index("-ctk") + 1] if "-ctk" in extra else "f16"
    ctv = extra[extra.index("-ctv") + 1] if "-ctv" in extra else "f16"
    kv_bytes_per_token = QWEN3_17B_KV_ELEMS * (CACHE_TYPE_BYTES.get(ctk, 2) + CACHE_TYPE_BYTES.get(ctv, 2))
    model_path = Path(a.model)
    emit("hello", task=task["id"], description=task.get("description"), turns=turns_text,
         answer_key=gt, early_detail=task.get("early_detail"), free=a.free, out=str(out), host=platform.node(),
         platform=platform.platform(), model=model_path.name,
         model_bytes=model_path.stat().st_size if model_path.exists() else None, n_ctx=a.ctx, threads=a.threads,
         cache_type_k=ctk, cache_type_v=ctv, kv_bytes_per_token=kv_bytes_per_token, server_args=a.server_args,
         client={k: v for k, v in vars(cfg).items()})

    srv = power = tele = None
    try:
        if a.url:
            srv = StreamingServer(a.url)
            emit("phase", name="ready", detail=f"using running server {a.url}")
        else:
            if cfg.slot_snapshot:
                SLOT_DIR.mkdir(parents=True, exist_ok=True)
                extra += ["--slot-save-path", str(SLOT_DIR)]
            emit("phase", name="spawn", detail=f"starting llama-server: {model_path.name}, {a.threads} threads, "
                                               f"ctx {a.ctx}, KV {ctk}/{ctv}")
            srv = StreamingServer.launch(a.server_bin, a.model, a.ctx, a.threads, a.port, extra,
                                         out / f"server_{attempt}.log")
            emit("phase", name="ready", load_s=round(srv.t_ready - srv.t_spawn, 2),
                 detail=f"model loaded from storage, server ready in {srv.t_ready - srv.t_spawn:.1f}s")
        power = PowerLogger(out) if a.power else None
        tele = Telemetry(srv, power.path if power else None)
        tele.start()
        snapshot = None
        if cfg.slot_snapshot:
            snapshot = SlotSnapshot(srv, tools, a.server_args)
            srv.snapshot_prefix = snapshot.prefix
            i = snapshot.info
            emit("phase", name="snapshot", n_tokens=i.get("n_tokens"), built=i["built"],
                 ms=(i.get("first_restore_ms") if not i["built"] else (i.get("build_s") or 0) * 1000),
                 detail=(f"system prompt + 30 tool schemas: {i['n_tokens']} tokens prefilled and saved in {i.get('build_s')}s"
                         if i["built"] else f"system prompt + 30 tool schemas: {i['n_tokens']} tokens restored "
                                            f"from disk in {(i['first_restore_ms'] or 0) / 1000:.2f}s"))
        props = srv.props()
        manifest = {"attempt": attempt, "args": vars(a), "client": vars(cfg), "server_cmd": getattr(srv, "cmd", None),
                    "server_ready_s": (srv.t_ready - srv.t_spawn) if srv.t_ready else None,
                    "props": {k: props.get(k) for k in ("model_path", "build_info")}, "repo_commit": git_commit(ROOT),
                    "llama_cpp_commit": git_commit(ROOT / "llama.cpp"), "host": platform.platform(),
                    "slot_snapshot": snapshot.info if snapshot else None}
        (out / f"run_{attempt}.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

        def on_step(rec):
            key = gt[rec["turn"]] if rec["turn"] < len(gt) else None
            calls = [{**c, "key": key_match(c, key, raw_schemas)} for c in rec["calls"]]
            emit("step", **{k: v for k, v in rec.items() if k not in ("tool_outputs", "calls")},
                 calls=calls, tool_outputs=[o[:3000] for o in rec["tool_outputs"]], answer_key_turn=key)

        task = {**task, "question": questions}
        tele.start_session()
        emit("phase", name="session", detail="session started")
        with open(out / "steps.jsonl", "a", encoding="utf-8") as steps_f:
            sess = run_session(task, srv, cfg, tools, schemas, GORILLA_TO_OPENAPI, steps_f, attempt,
                               srv.t_spawn, snapshot, on_step=on_step)
        if power:
            sess["energy"] = power.energy(task["id"], sess["t_start"], sess["t_end"])
        sess["throttled_end"] = read_throttled()
        (out / "sessions.jsonl").write_text(json.dumps(sess, default=str) + "\n", encoding="utf-8")
        emit("session", **sess)
    except SystemExit as e:
        emit("error", message=f"stopped (exit {e.code})")
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        emit("error", message=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        raise
    finally:
        if tele:
            tele.stop_ev.set()
        if power:
            power.stop()
        if srv:
            srv.stop()
        emit("bye")


if __name__ == "__main__":
    main()
