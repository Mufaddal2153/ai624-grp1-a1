"""Live demo dashboard (Task 8): pick a task, run it on the Pi, watch it happen (stdlib only).

    py -3 dashboard/live_server.py            # then open http://127.0.0.1:8770   (or start_live.cmd)

Runs `python3 -u -m harness.live` on the Pi over ssh (BatchMode) and relays its event lines to the browser as
server-sent events. Nothing but the harness and llama-server runs on the Pi: the page, this relay and the recording
live on the laptop. Targets:
  pi      the real thing (final stack, power logged)                          PI_HOST, PI_REPO env vars
  local   rehearsal on the laptop (LIVE_SERVER_BIN / LIVE_SERVER_ARGS env vars, Vulkan build by default)
  replay  plays a recorded run back at its original pace (fallback if the Pi or network fails during the demo)
Every run's events are recorded to dashboard/recordings/<target>-<task>_<time>.jsonl, so any run can be replayed.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(HERE, "recordings")
PI_HOST = os.environ.get("PI_HOST", "ai624-grp1@ai624-grp1-pi")
PI_REPO = os.environ.get("PI_REPO", "~/ai624-grp1-a1")
PORT = int(os.environ.get("LIVE_PORT", "8770"))
LOCAL_BIN = os.environ.get("LIVE_SERVER_BIN", "external/llama-win-vulkan/llama-server.exe")
LOCAL_ARGS = os.environ.get("LIVE_SERVER_ARGS", "--cache-ram 0 -ngl 99 -ctk q8_0 --spec-type ngram-simple "
                                                "--spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 8")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10"]
sys.path.insert(0, ROOT)


class Run:
    """The one active (or last) run: its process, its events, and the clients waiting for more."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.events = []          # (seq, json string)
        self.seq = 0
        self.proc = None
        self.meta = {}
        self.rec = None
        self.active = False
        self.replay_stop = threading.Event()

    def push(self, ev):
        with self.cond:
            self.seq += 1
            ev["seq"] = self.seq
            line = json.dumps(ev, ensure_ascii=False)
            self.events.append((self.seq, line))
            if self.rec and ev.get("ev") not in ("run_start", "run_end"):
                self.rec.write(json.dumps({k: v for k, v in ev.items() if k != "seq"}, ensure_ascii=False) + "\n")
                self.rec.flush()
            self.cond.notify_all()

    def since(self, seq, timeout=15):
        with self.cond:
            if self.seq <= seq:
                self.cond.wait(timeout)
            first = self.events[0][0] if self.events else self.seq + 1
            if seq < first - 1:          # client is behind a reset: send the whole current run
                seq = first - 1
            return [line for s, line in self.events if s > seq]


RUN = Run()


def start_run(body):
    target, task, free = body.get("target", "pi"), body.get("task"), bool(body.get("free"))
    if RUN.active:
        return {"ok": False, "error": "a run is active; stop it first"}
    if not free and not task and target != "replay":
        return {"ok": False, "error": "pick a task"}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with RUN.cond:
        RUN.events, RUN.active, RUN.proc = [], True, None
        RUN.replay_stop = threading.Event()
        RUN.meta = {"target": target, "task": task or ("free" if free else body.get("recording")), "stamp": stamp,
                    "free": free, "speed": float(body.get("speed") or 1) if target == "replay" else 1}
        RUN.rec = None
        if target != "replay":
            os.makedirs(REC_DIR, exist_ok=True)
            RUN.rec = open(os.path.join(REC_DIR, f"{target}-{RUN.meta['task']}_{stamp}.jsonl"), "w", encoding="utf-8")
    RUN.push({"ev": "run_start", "t": time.time(), **RUN.meta})

    live_args = ["--free"] if free else ["--task", task]
    if target == "pi":
        remote = f"cd {PI_REPO} && exec python3 -u -m harness.live {' '.join(live_args)} --power"
        cmd = SSH + [PI_HOST, remote]
    elif target == "local":
        cmd = [sys.executable, "-u", "-m", "harness.live", *live_args, "--server-bin", LOCAL_BIN,
               "--server-args", LOCAL_ARGS]
    elif target == "replay":
        path = os.path.join(REC_DIR, os.path.basename(body.get("recording", "")))
        if not os.path.exists(path):
            finish(f"no recording {path}")
            return {"ok": False, "error": "recording not found"}
        threading.Thread(target=replay, args=(path, float(body.get("speed") or 1)), daemon=True).start()
        return {"ok": True}
    else:
        finish("unknown target")
        return {"ok": False, "error": "unknown target"}

    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    try:
        RUN.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **kw)
    except OSError as e:
        finish(f"could not start: {e}")
        return {"ok": False, "error": str(e)}
    threading.Thread(target=pump, args=(RUN.proc,), daemon=True).start()
    return {"ok": True}


def pump(proc):
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("@@EV "):
            try:
                RUN.push(json.loads(line[5:]))
                continue
            except ValueError:
                pass
        if line.strip():
            RUN.push({"ev": "log", "t": time.time(), "text": line[-2000:]})
    proc.wait()
    finish(f"process exited with {proc.returncode}")


def replay(path, speed):
    evs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                evs.append(json.loads(line))
            except ValueError:
                pass
    RUN.push({"ev": "log", "t": time.time(), "text": f"REPLAY of {os.path.basename(path)} at {speed}x"})
    t_rec0, t_wall0 = (evs[0]["t"] if evs else 0), time.time()
    for ev in evs:
        wait = (ev["t"] - t_rec0) / speed - (time.time() - t_wall0)
        if wait > 0 and RUN.replay_stop.wait(min(wait, 30)):
            break
        RUN.push({**ev, "replay": True})
    finish("replay finished")


def finish(reason):
    with RUN.cond:
        if not RUN.active:
            return
        RUN.active = False
        if RUN.rec:
            RUN.rec.close()
            RUN.rec = None
    RUN.push({"ev": "run_end", "t": time.time(), "reason": reason})


def stop_run():
    if not RUN.active:
        return {"ok": True, "note": "nothing running"}
    RUN.replay_stop.set()
    t = RUN.meta.get("target")
    RUN.push({"ev": "log", "t": time.time(), "text": "stop requested"})
    if t == "pi":
        # SIGTERM the remote harness: its finally block stops llama-server and the power logger.
        subprocess.run(SSH + [PI_HOST, "pkill -TERM -f 'harness.live' || true"], capture_output=True, timeout=20)
    elif t == "local" and RUN.proc:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(RUN.proc.pid)], capture_output=True) if os.name == "nt" \
            else RUN.proc.terminate()

    def later(p=RUN.proc):
        time.sleep(25)
        if p and p.poll() is None:
            p.kill()
    threading.Thread(target=later, daemon=True).start()
    return {"ok": True}


def send_input(text):
    p = RUN.proc
    if not (RUN.active and p and p.stdin):
        return {"ok": False, "error": "no run waiting for input"}
    try:
        p.stdin.write((text.replace("\n", " ").strip() + "\n").encode("utf-8"))
        p.stdin.flush()
    except OSError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True}


_tasks_cache = None


def list_tasks():
    global _tasks_cache
    if _tasks_cache is not None:
        return _tasks_cache
    out = []

    def jl(p):
        try:
            with open(os.path.join(ROOT, p), encoding="utf-8") as f:
                return [json.loads(l) for l in f if l.strip()]
        except OSError:
            return []
    for t in jl("tasks/demo_tasks.jsonl"):
        out.append({"id": t["id"], "group": "Demo (unseen, outside the trace set)", "description": t.get("description"),
                    "turns": [q[-1]["content"] for q in t["question"]], "early_detail": t.get("early_detail")})
    for t in jl("tasks/custom_tasks.jsonl"):
        if t.get("split") == "test":
            out.append({"id": t["id"], "group": "Custom long tasks (test split)", "description": t.get("description"),
                        "turns": [q[-1]["content"] for q in t["question"]], "early_detail": t.get("early_detail")})
    try:
        from harness import bfcl
        bfcl.use_bfcl()
        split = json.load(open(os.path.join(ROOT, "tasks/bfcl_split.json"), encoding="utf-8"))
        for t in bfcl.load_tasks(",".join(split["test"])):
            out.append({"id": t["id"], "group": "BFCL long-context (test split)", "description": None,
                        "turns": [q[-1]["content"] for q in t["question"]]})
    except Exception as e:  # noqa: BLE001
        print("BFCL test tasks not listed:", e)
    _tasks_cache = out
    return out


def list_recordings():
    files = sorted(glob.glob(os.path.join(REC_DIR, "*.jsonl")), key=os.path.getmtime, reverse=True)
    out = []
    for f in files:
        n, ok = 0, None
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    n += 1
                    if '"ev": "session"' in line:
                        ok = json.loads(line).get("session_success")
        except OSError:
            continue
        out.append({"name": os.path.basename(f), "events": n, "success": ok, "complete": ok is not None,
                    "mtime": os.path.getmtime(f)})
    return out


_pi_cache = {"t": 0, "data": None}


def pi_status():
    if time.time() - _pi_cache["t"] < 8 and _pi_cache["data"]:
        return _pi_cache["data"]
    script = ("echo gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor); vcgencmd get_throttled; "
              "echo temp=$(cat /sys/class/thermal/thermal_zone0/temp); "
              "awk '/MemTotal|MemAvailable/{print $1$2}' /proc/meminfo; "
              "echo busy=$(pgrep -f 'llama-se[r]ver|llama-be[n]ch|harnes[s][.]' | wc -l); "
              f"cd {PI_REPO} 2>/dev/null && echo live=$(test -f harness/live.py && echo yes || echo no)")
    try:
        r = subprocess.run(SSH + [PI_HOST, script], capture_output=True, timeout=15)
        txt = r.stdout.decode("utf-8", "replace")
        d = {"ok": r.returncode == 0, "error": r.stderr.decode("utf-8", "replace")[-300:] if r.returncode else None}
        for line in txt.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
            elif ":" in line:
                k, v = line.split(":", 1)
                d[k.strip()] = v.strip()
    except Exception as e:  # noqa: BLE001
        d = {"ok": False, "error": str(e)}
    _pi_cache.update(t=time.time(), data=d)
    return d


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            b = open(os.path.join(HERE, "live.html"), "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)
        elif u.path == "/api/tasks":
            self._json(list_tasks())
        elif u.path == "/api/recordings":
            self._json(list_recordings())
        elif u.path == "/api/pi":
            self._json(pi_status())
        elif u.path == "/api/state":
            self._json({"active": RUN.active, "meta": RUN.meta, "seq": RUN.seq})
        elif u.path == "/api/events":
            since = int(parse_qs(u.query).get("since", ["0"])[0])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    lines = RUN.since(since)
                    if not lines:
                        self.wfile.write(b": ping\n\n")
                    for line in lines:
                        self.wfile.write(b"data: " + line.encode("utf-8") + b"\n\n")
                        since = json.loads(line)["seq"]
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
        else:
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            body = {}
        p = urlparse(self.path).path
        if p == "/api/run":
            self._json(start_run(body))
        elif p == "/api/stop":
            self._json(stop_run())
        elif p == "/api/input":
            self._json(send_input(body.get("text", "")))
        else:
            self.send_error(404)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    srv.daemon_threads = True
    print(f"live demo dashboard: http://127.0.0.1:{PORT}   (Pi: {PI_HOST}:{PI_REPO})")
    threading.Thread(target=list_tasks, daemon=True).start()
    srv.serve_forever()
