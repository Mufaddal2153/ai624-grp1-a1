"""Live project dashboard for AI624 A1 (stdlib only).

    py -3 dashboard/server.py            # then open http://127.0.0.1:8765

Collects, in background threads:
  * laptop: every run folder in results/runs (sessions.jsonl / steps.jsonl), running harness and
    llama-server processes, git state, results/lineage.md tables, dashboard/plan.json;
  * Pi (over ssh, BatchMode): tmux sessions, top processes, temperature, throttling, governor, fan,
    PMIC power, run folders, bench folders, night*.log progress. Only cheap shell commands run on the
    Pi (no Python), and less often while a measurement is active, to keep measurements clean.
The page polls /api/state every few seconds.
"""
import glob
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
PI_HOST = os.environ.get("PI_HOST", "ai624-grp1@ai624-grp1-pi")
PI_REPO = "~/ai624-grp1-a1"
PORT = int(os.environ.get("DASH_PORT", "8765"))
LAPTOP_EVERY = 8          # s
PI_EVERY_IDLE = 30        # s
PI_EVERY_BUSY = 60        # s while llama-bench / llama-server / harness runs on the Pi

STATE = {"laptop": {}, "pi": {"ok": False, "error": "not polled yet"}, "lineage": {}, "plan": {}, "git": {}}
LOCK = threading.Lock()
PI_BENCH_CACHE = {}       # bench dir -> parsed results (completed benches only)

SPLIT_SIZES = {"dev": 26, "test": 15}   # 22 BFCL + 4 custom / 11 BFCL + 4 custom


# ----------------------------------------------------------------------------- helpers
def sh(cmd, timeout=20, input_=None):
    try:
        # bytes in/out: text mode on Windows would turn \n into \r\n in the script piped to the Pi's bash
        r = subprocess.run(cmd, capture_output=True, timeout=timeout,
                           input=input_.encode("utf-8") if input_ is not None else None)
        dec = lambda b: (b or b"").decode("utf-8", "replace").replace("\r\n", "\n")  # noqa: E731
        return r.returncode, dec(r.stdout), dec(r.stderr)
    except Exception as e:  # noqa: BLE001
        return -1, "", str(e)


def read_jsonl(path):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def last_line(path, maxbytes=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - maxbytes))
            lines = [l for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
            return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


def expected_sessions(split):
    if not split or split == "None":
        return None
    if split in SPLIT_SIZES:
        return SPLIT_SIZES[split]
    return len([s for s in split.split(",") if s.strip()])


def summarize_sessions(sessions):
    s = {"done": len(sessions), "success": 0, "turns_ok": 0, "turns": 0, "valid": 0, "calls": 0,
         "overflows": 0, "wall_s": 0.0, "energy_j": 0.0, "generated": 0, "processed": 0, "cached": 0,
         "tasks": []}
    have_energy = False
    for x in sessions:
        s["success"] += bool(x.get("session_success"))
        ptc = x.get("per_turn_correct") or []
        s["turns_ok"] += sum(1 for p in ptc if p)
        s["turns"] += x.get("turns") or len(ptc)
        s["valid"] += x.get("valid_calls") or 0
        s["calls"] += x.get("calls") or 0
        s["overflows"] += (x.get("error") == "context_overflow")
        s["wall_s"] += x.get("wall_s") or 0
        s["generated"] += x.get("generated") or 0
        s["processed"] += x.get("prompt_processed") or 0
        s["cached"] += x.get("prompt_cached") or 0
        e = x.get("energy") or {}
        if e.get("energy_j"):
            have_energy = True
            s["energy_j"] += e["energy_j"]
        s["tasks"].append({
            "task": x.get("task", "").replace("multi_turn_long_context_", "bfcl_").replace("custom_long_context_", "custom_"),
            "ok": bool(x.get("session_success")),
            "turns": f"{sum(1 for p in ptc if p)}/{x.get('turns') or len(ptc)}",
            "err": x.get("error") or x.get("official_error_type") or "",
            "wall_s": round(x.get("wall_s") or 0),
            "early": x.get("early_detail"),
        })
    if not have_energy:
        s["energy_j"] = None
    return s


# ----------------------------------------------------------------------------- laptop
def laptop_processes():
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|llama' } | "
          "Select-Object ProcessId,Name,CreationDate,CommandLine | ConvertTo-Json -Compress")
    rc, out, _ = sh(["powershell", "-NoProfile", "-Command", ps], timeout=30)
    if rc != 0 or not out.strip():
        return []
    try:
        data = json.loads(out)
    except ValueError:
        return []
    if isinstance(data, dict):
        data = [data]
    procs = []
    for p in data:
        cl = p.get("CommandLine") or ""
        if p.get("Name", "").lower() == "py.exe":
            continue  # launcher duplicate of python.exe
        if "dashboard" in cl and "server.py" in cl:
            continue
        cd = p.get("CreationDate")
        if isinstance(cd, str):
            m = re.search(r"/Date\((\d+)\)/", cd)
            cd = int(m.group(1)) / 1000 if m else None
        elif isinstance(cd, dict):
            cd = None
        procs.append({"pid": p.get("ProcessId"), "name": p.get("Name"), "started": cd, "cmd": cl})
    return procs


def parse_run_dir(d, running_tags):
    name = os.path.basename(d)
    runs = sorted(glob.glob(os.path.join(d, "run_*.json")))
    args, server_bin = {}, ""
    if runs:
        try:
            with open(runs[-1], encoding="utf-8") as f:
                rj = json.load(f)
            args = rj.get("args", {})
            server_bin = " ".join(rj.get("server_cmd") or []) or args.get("server_bin", "")
        except (OSError, ValueError):
            pass
    is_oracle = name.startswith("oracle")
    where = "laptop" if ("llama-win" in server_bin or name.endswith("-host") or "-host_" in name or "-host-" in name
                         or "host" in name.split("_")[0]) else ("pi" if server_bin or glob.glob(os.path.join(d, "env_*.json")) else "laptop")
    oracle = None
    if is_oracle:
        turns = read_jsonl(os.path.join(d, "oracle_turns.jsonl"))
        try:
            with open(os.path.join(d, "oracle_run.json"), encoding="utf-8") as f:
                args = json.load(f).get("args", {}) or args
        except (OSError, ValueError):
            pass
        bytask = {}
        for t in turns:
            bytask.setdefault(t.get("task"), []).append(t)
        graded = [t for t in turns if t.get("correct") is not None]
        oracle = {"turns": len(turns), "fit16": sum(1 for t in turns if t.get("fits_16k")),
                  "tasks": len(bytask), "tasks_fit": sum(1 for ts in bytask.values() if all(x.get("fits_16k") for x in ts)),
                  "max_tokens": max([t.get("max_prompt_tokens") or 0 for t in turns], default=0),
                  "graded": len(graded), "correct": sum(1 for t in graded if t.get("correct"))}
    sessions = read_jsonl(os.path.join(d, "sessions.jsonl"))
    summ = summarize_sessions(sessions)
    tag = args.get("tag") or name.rsplit("_", 1)[0]
    split = args.get("split")
    exp = expected_sessions(split)
    files = glob.glob(os.path.join(d, "*"))
    mtime = max([os.path.getmtime(f) for f in files] + [os.path.getmtime(d)])
    running = tag in running_tags and (time.time() - mtime) < 3600
    cur = None
    if running:
        st = last_line(os.path.join(d, "steps.jsonl"))
        if st:
            cur = {"task": st.get("task"), "turn": st.get("turn"), "step": st.get("step"), "kind": st.get("kind"),
                   "prompt_tokens": st.get("prompt_tokens"), "t_end": st.get("t_end")}
    eta = None
    if running and exp and summ["done"] and summ["done"] < exp:
        eta = summ["wall_s"] / summ["done"] * (exp - summ["done"])
    cfg = []
    for k, label in (("model", None), ("ctx", "ctx"), ("cache_prompt", "cache"), ("append_prompt", "append"),
                     ("compact_outputs", "compact"), ("compact_lists", "lists"), ("n_predict", "n_predict"), ("power", "power")):
        v = args.get(k)
        if v in (None, "None", "False", ""):
            continue
        if k == "model":
            cfg.append(os.path.basename(v).replace("Qwen3-1.7B-", "").replace(".gguf", ""))
        elif v == "True":
            cfg.append(label)
        elif k == "n_predict" and v == "512":
            continue
        else:
            cfg.append(f"{label}={v}")
    status = "running" if running else ("oracle" if is_oracle else
                                        ("complete" if exp and summ["done"] >= exp else ("partial" if exp else "done")))
    return {"name": name, "tag": tag, "where": where, "split": split, "expected": exp, "status": status,
            "mtime": mtime, "config": " · ".join(cfg), "summary": summ, "oracle": oracle, "current": cur, "eta_s": eta}


def collect_laptop():
    procs = laptop_processes()
    running_tags = set()
    jobs = []
    for p in procs:
        m = re.search(r"--tag\s+(\S+)", p["cmd"])
        if m and "python" in (p["name"] or "").lower():
            running_tags.add(m.group(1))
            mod = re.search(r"-m\s+(\S+)", p["cmd"])
            jobs.append({"pid": p["pid"], "kind": mod.group(1) if mod else "python", "tag": m.group(1),
                         "started": p["started"], "cmd": p["cmd"]})
        elif "llama" in (p["name"] or "").lower():
            port = re.search(r"--port\s+(\d+)", p["cmd"])
            model = re.search(r"-m\s+(\S+)", p["cmd"])
            jobs.append({"pid": p["pid"], "kind": p["name"], "tag": f"port {port.group(1) if port else '?'}",
                         "started": p["started"], "cmd": p["cmd"],
                         "model": os.path.basename(model.group(1)) if model else ""})
        elif "python" in (p["name"] or "").lower() and p["cmd"]:
            jobs.append({"pid": p["pid"], "kind": "python", "tag": "", "started": p["started"], "cmd": p["cmd"]})
    runs = [parse_run_dir(d, running_tags) for d in glob.glob(os.path.join(ROOT, "results", "runs", "*")) if os.path.isdir(d)]
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    benches = sorted(os.path.basename(d) for d in glob.glob(os.path.join(ROOT, "results", "bench", "*")) if os.path.isdir(d))
    models = []
    for f in glob.glob(os.path.join(ROOT, "models", "*.gguf")):
        models.append({"name": os.path.basename(f), "gib": round(os.path.getsize(f) / 2**30, 2)})
    return {"jobs": jobs, "runs": runs, "benches": benches, "models": sorted(models, key=lambda m: m["name"]),
            "t": time.time()}


def collect_git():
    def g(*a):
        return sh(["git", "-C", ROOT, *a], timeout=15)[1].strip()
    return {"branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "head": g("log", "-1", "--format=%h %s (%cr)"),
            "log": g("log", "-12", "--format=%h|%cr|%an|%s").splitlines(),
            "status": g("status", "--porcelain").splitlines(),
            "ahead": g("rev-list", "--count", "main..HEAD"),
            "t": time.time()}


def md_tables(path):
    """Return [{heading, header, rows}] for every markdown table, plus step-note headings."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return {"tables": [], "steps": [], "mtime": None}
    tables, steps, heading, cur = [], [], "", None
    for line in text.splitlines():
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            if line.startswith("### S"):
                m = re.match(r"###\s+(S\w+):\s*(.*)", line)
                if m:
                    st = re.search(r"\*\*([^*]+?)\.?\*\*", m.group(2))
                    steps.append({"id": m.group(1), "title": re.sub(r"\*\*.*?\*\*", "", m.group(2)).strip(" ."),
                                  "status": st.group(1) if st else ""})
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cur is None:
                cur = {"heading": heading, "header": cells, "rows": []}
            elif all(re.fullmatch(r":?-+:?", c) for c in cells):
                pass
            else:
                cur["rows"].append(cells)
        elif cur is not None:
            tables.append(cur)
            cur = None
    if cur:
        tables.append(cur)
    return {"tables": tables, "steps": steps, "mtime": os.path.getmtime(path), "text": text}


# ----------------------------------------------------------------------------- Pi
PI_SCRIPT = r"""
cd %(repo)s 2>/dev/null || exit 3
echo '@@tmux'; tmux ls 2>&1
echo '@@ps'; ps -eo pid,etimes,pcpu,rss,args --sort=-pcpu | head -8 | cut -c1-400
echo '@@vc'; vcgencmd measure_temp; vcgencmd get_throttled; vcgencmd measure_clock arm
echo '@@pmic'; vcgencmd pmic_read_adc
echo '@@gov'; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
echo '@@load'; cat /proc/loadavg; cut -d' ' -f1 /proc/uptime; free -b | sed -n 2p
echo '@@fan'; cat /sys/devices/platform/cooling_fan/hwmon/*/fan1_input 2>/dev/null; cat /sys/devices/platform/cooling_fan/hwmon/*/pwm1 2>/dev/null
echo '@@git'; git log --oneline -1; git rev-parse --abbrev-ref HEAD
echo '@@runs'; for d in results/runs/*/; do d=${d%%/}; n=$(cat "$d"/sessions.jsonl 2>/dev/null | wc -l); m=$(stat -c %%Y "$d" "$d"/* 2>/dev/null | sort -n | tail -1); sp=$(grep -o '"split": "[^"]*"' "$d"/run_*.json 2>/dev/null | head -1 | cut -d'"' -f4); echo "$(basename "$d") $n $m $sp"; done
echo '@@bench'; for d in results/bench/*/; do d=${d%%/}; n=$(cat "$d"/bench_*.jsonl 2>/dev/null | wc -l); echo "$(basename "$d") $(stat -c %%Y "$d") $n"; done
echo '@@newest'; d=$(ls -td results/runs/*/ 2>/dev/null | head -1); echo "$d"; tail -n1 "$d"/steps.jsonl 2>/dev/null | cut -c1-1500; echo; tail -n1 "$d"/sessions.jsonl 2>/dev/null | cut -c1-3000
echo '@@logs'; for f in $(ls -t results/night*.log 2>/dev/null | head -3); do echo "## $f $(stat -c %%Y $f) $(wc -l < $f)"; grep -E '^(== (output|done)|NIGHT|ABORT|STREAM|DECISION)|^== [0-9]{2}:[0-9]{2}:[0-9]{2} |^ +[0-9]{2}:[0-9]{2}:[0-9]{2} [^ ]+ done' $f | tail -60; echo '#tail'; tail -n 12 $f | cut -c1-300; done
echo '@@scripts'; for f in pi/night*.sh; do echo "## $f"; grep -nE '(pi/run_llama_bench.sh|-m harness\.|^\s*for [a-z]+ in |^run [a-z0-9_-]+ )' $f | grep -v '^[0-9]*:\s*#'; done
echo '@@models'; ls -l models/*.gguf 2>/dev/null | awk '{print $5, $9}'
echo '@@end'
"""


def parse_pi(out):
    sec, cur = {}, None
    for line in out.splitlines():
        if line.startswith("@@"):
            cur = line[2:].strip()
            sec[cur] = []
        elif cur:
            sec[cur].append(line)
    pi = {"ok": True, "t": time.time()}
    pi["tmux"] = [l for l in sec.get("tmux", []) if l and "no server" not in l]
    procs = []
    for l in sec.get("ps", [])[1:]:
        parts = l.split(None, 4)
        if len(parts) == 5:
            procs.append({"pid": parts[0], "etime_s": int(parts[1]), "cpu": float(parts[2]),
                          "rss_gib": round(int(parts[3]) / 2**20, 2), "cmd": parts[4]})
    pi["procs"] = procs
    vc = " ".join(sec.get("vc", []))
    m = re.search(r"temp=([\d.]+)", vc); pi["temp_c"] = float(m.group(1)) if m else None
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", vc); pi["throttled"] = m.group(1) if m else None
    m = re.search(r"frequency\(\d+\)=(\d+)", vc); pi["arm_mhz"] = round(int(m.group(1)) / 1e6) if m else None
    cur_a, volt = {}, {}
    for l in sec.get("pmic", []):
        m = re.match(r"\s*(\S+)_([AV]) (?:current|volt)\(\d+\)=([\d.]+)", l)
        if m:
            (cur_a if m.group(2) == "A" else volt)[m.group(1)] = float(m.group(3))
    pi["power_w"] = round(sum(cur_a[k] * volt[k] for k in cur_a if k in volt), 2) if cur_a else None
    pi["ext5v"] = volt.get("EXT5V")
    pi["governor"] = (sec.get("gov") or [""])[0].strip()
    load = sec.get("load", [])
    if load:
        pi["loadavg"] = load[0].split()[:3]
        try:
            pi["uptime_s"] = float(load[1])
        except (IndexError, ValueError):
            pi["uptime_s"] = None
        if len(load) > 2:
            f = load[2].split()
            try:
                pi["mem_used_gib"] = round(int(f[2]) / 2**30, 2); pi["mem_total_gib"] = round(int(f[1]) / 2**30, 2)
            except (IndexError, ValueError):
                pass
    fan = [l.strip() for l in sec.get("fan", []) if l.strip()]
    pi["fan_rpm"] = int(fan[0]) if fan else None
    pi["fan_pwm"] = int(fan[1]) if len(fan) > 1 else None
    g = sec.get("git", [])
    pi["git"] = g[0] if g else ""
    pi["git_branch"] = g[1] if len(g) > 1 else ""
    runs = []
    for l in sec.get("runs", []):
        p = l.split()
        if len(p) >= 3 and p[2].isdigit():
            sp = p[3] if len(p) > 3 else None
            runs.append({"name": p[0], "done": int(p[1]), "mtime": int(p[2]), "split": sp, "expected": expected_sessions(sp)})
    pi["runs"] = sorted(runs, key=lambda r: r["mtime"], reverse=True)
    benches = []
    for l in sec.get("bench", []):
        p = l.split()
        if len(p) >= 3:
            benches.append({"name": p[0], "mtime": int(p[1]), "lines": int(p[2])})
    pi["benches"] = sorted(benches, key=lambda b: b["mtime"], reverse=True)
    nw = sec.get("newest", [])
    pi["newest_run"] = {"dir": nw[0].strip().rstrip("/").split("/")[-1] if nw else None}
    for l in nw[1:]:
        try:
            j = json.loads(l)
        except ValueError:
            continue
        if "session_success" in j:
            pi["newest_run"]["last_session"] = {k: j.get(k) for k in ("task", "session_success", "per_turn_correct", "wall_s", "error")}
        else:
            pi["newest_run"]["last_step"] = {k: j.get(k) for k in ("task", "turn", "step", "kind", "prompt_tokens", "t_end")}
    # night logs + scripts -> queue progress
    logs, curlog = [], None
    for l in sec.get("logs", []):
        if l.startswith("## "):
            p = l[3:].split()
            curlog = {"file": p[0], "mtime": int(p[1]), "lines": int(p[2]), "events": [], "tail": []}
            logs.append(curlog); intail = False
        elif l == "#tail":
            intail = True
        elif curlog is not None:
            (curlog["tail"] if intail else curlog["events"]).append(l)
    scripts, curs = {}, None
    for l in sec.get("scripts", []):
        if l.startswith("## "):
            curs = l[3:].strip(); scripts[curs] = []
        elif curs:
            scripts[curs].append(l)
    pi["queues"] = []
    seen_base = set()
    for lg in sorted(logs, key=lambda x: -x["mtime"]):
        if os.path.basename(lg["file"]).split("_")[0].replace(".log", "") in seen_base:
            continue
        seen_base.add(os.path.basename(lg["file"]).split("_")[0].replace(".log", ""))
        base = os.path.basename(lg["file"]).split("_")[0].replace(".log", "")   # night0
        script = scripts.get(f"pi/{base}.sh", [])
        planned, ntests, harness_tags = [], {}, set()
        for l in script:
            body = l.split(":", 1)[1] if ":" in l else l
            m = re.match(r"\s*run\s+([a-z0-9_-]+)\s", body)   # night1-style: run <out dir> <threads> ...
            if m:
                planned.append(m.group(1)); harness_tags.add(m.group(1))
                continue
            m = re.search(r"--tag\s+(\S+)", body)
            if m and m.group(1).startswith('"'):   # e.g. --tag "$out" inside night1's run() helper
                continue
            if m:
                planned.append(m.group(1))
                dm = re.search(r"--depths\s+(\S+)", body)
                nd = len(dm.group(1).split(",")) if dm else 4
                ntests[m.group(1)] = nd * (1 if re.search(r"\s-p\s+0\b", body) else 2)
        # expand for-loops like thr-t$t over "for t in 1 2 3 4"
        full = "\n".join(s.split(":", 1)[1] if ":" in s else s for s in script)
        expanded = []
        for t in planned:
            if "$" in t:
                var = re.search(r"\$\{?(\w+)\}?", t).group(1)
                pos = full.find(t)
                vals = re.findall(rf"for {var} in ([^;\n]+);", full[:pos])[-1:] or re.findall(rf"for {var} in ([^;\n]+);", full)
                # pick the loop whose body uses this tag: use all candidate value lists, dedupe
                vs = vals[0].split() if vals else ["?"]
                for v in vs:
                    nt = re.sub(rf"\$\{{?{var}\}}?", v, t)
                    ntests[nt] = ntests.get(t)
                    expanded.append(nt)
            else:
                expanded.append(t)
        outputs = [re.search(r"/(bench|runs)/([^/\s]+)$", e) for e in lg["events"] if e.startswith("== output")]
        dones = [re.search(r"/(bench|runs)/([^/\s]+)$", e) for e in lg["events"] if e.startswith("== done")]
        started = [m.group(2) for m in outputs if m]
        finished = {m.group(2) for m in dones if m}
        # night1-style harness runs: "== HH:MM:SS <dir> ..." starts, "   HH:MM:SS <dir> done" finishes
        for e in lg["events"]:
            m = re.match(r"== \d\d:\d\d:\d\d (\S+)", e)
            if m and m.group(1) in harness_tags:
                started.append(m.group(1))
            m = re.match(r"\s+\d\d:\d\d:\d\d (\S+) done", e)
            if m and m.group(1) in harness_tags:
                finished.add(m.group(1))
        lg["decisions"] = [e[len("DECISION "):] for e in lg["events"] if e.startswith("DECISION ")]
        finished_done = any(e.startswith("NIGHT") and "DONE" in e for e in lg["events"])
        items = []
        for tag in dict.fromkeys(expanded):
            dirs = [s for s in started if s == tag or s.rsplit("_", 2)[0] == tag]
            d = dirs[-1] if dirs else None
            if d and d in finished:
                st = "done"
            elif d and not finished_done:
                st = "running"
            elif d:
                st = "done"
            else:
                st = "pending"
            items.append({"tag": tag, "dir": d, "status": st, "tests": ntests.get(tag)})
        active = (not finished_done) and bool(pi["tmux"])
        for it in items:
            if it["status"] == "running" and not active:
                it["status"] = "stopped"
        lines_now = {b["name"]: b["lines"] for b in benches}
        runs_now = {r["name"]: r for r in runs}
        for it in items:
            if it["status"] == "running" and it["dir"]:
                it["bench_lines"] = lines_now.get(it["dir"])
            if it["tag"] in harness_tags:
                it["kind"] = "run"
                r = runs_now.get(it["dir"] or it["tag"])
                if r:
                    it["sessions_done"], it["sessions_total"] = r["done"], r["expected"]
                if it["status"] == "running" and pi["newest_run"].get("dir") == it["dir"]:
                    it["current"] = pi["newest_run"].get("last_step")
                    it["last_session"] = pi["newest_run"].get("last_session")
        lg["items"] = items
        lg["finished"] = finished_done
        lg["active"] = active
        pi["queues"].append(lg)
    pi["models"] = [{"bytes": int(l.split()[0]), "name": os.path.basename(l.split()[1])} for l in sec.get("models", []) if l.split() and l.split()[0].isdigit()]
    pi["busy"] = any(re.search(r"llama-(bench|server)|harness\.run", p["cmd"]) for p in procs)
    return pi


PI_BENCH_FETCH = r"""cd %(repo)s/results/bench && for d in %(dirs)s; do echo "## $d"; cat "$d"/bench_*.jsonl 2>/dev/null; cat "$d"/energy.jsonl 2>/dev/null | head -5; done"""


def fetch_pi_benches(names):
    if not names:
        return
    rc, out, err = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", PI_HOST, "bash -s"],
                      timeout=60, input_=PI_BENCH_FETCH % {"repo": PI_REPO, "dirs": " ".join(names)})
    if rc != 0:
        return
    cur = None
    for line in out.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            PI_BENCH_CACHE[cur] = {"tests": [], "energy": []}
            continue
        if not cur or not line.startswith("{"):
            continue
        try:
            j = json.loads(line)
        except ValueError:
            continue
        if "avg_ts" in j:
            np_, ng = int(j.get("n_prompt") or 0), int(j.get("n_gen") or 0)
            PI_BENCH_CACHE[cur]["tests"].append({
                "test": f"pp{np_}" if np_ else f"tg{ng}", "depth": int(j.get("n_depth") or 0),
                "tps": round(float(j["avg_ts"]), 2), "threads": j.get("n_threads"),
                "ctk": j.get("type_k"), "ctv": j.get("type_v"), "fa": j.get("flash_attn")})
        elif "mean_w" in j or "energy_j" in j:
            PI_BENCH_CACHE[cur]["energy"].append({k: j.get(k) for k in ("mean_w", "energy_j", "temp_max_c", "throttled_bits", "duration_s")})


def collect_pi():
    rc, out, err = sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", PI_HOST, "bash -s"],
                      timeout=45, input_=PI_SCRIPT % {"repo": PI_REPO})
    if rc != 0 or "@@end" not in out:
        return {"ok": False, "error": (err or out or f"ssh exit {rc}").strip()[-400:], "t": time.time()}
    pi = parse_pi(out)
    running_dirs = {it["dir"] for q in pi["queues"] for it in q["items"] if it["status"] == "running"}
    want = [b["name"] for b in pi["benches"] if b["name"] not in PI_BENCH_CACHE or b["name"] in running_dirs]
    try:
        fetch_pi_benches(want[:40])
    except Exception:  # noqa: BLE001
        pass
    pi["bench_results"] = {k: v for k, v in PI_BENCH_CACHE.items() if k in {b["name"] for b in pi["benches"]}}
    return pi


# ----------------------------------------------------------------------------- plan status
def eval_plan(plan, laptop, pi):
    """Give every plan item auto_status (done/running/partial/pending) and, when running, a 'live' block."""
    lruns = laptop.get("runs", [])
    pi_ok = bool(pi.get("ok"))
    pruns = (pi.get("runs") or []) if pi_ok else []
    pbench = {b["name"].rsplit("_", 2)[0] for b in (pi.get("benches") or [])} if pi_ok else set()
    pbench |= {b.rsplit("_", 2)[0] for b in laptop.get("benches", [])}
    qitems = [(q, it) for q in (pi.get("queues") or []) for it in q["items"]]
    lineage_text = STATE.get("lineage", {}).get("text", "")

    def check(c):
        k = c.get("kind")
        if k == "laptop_run":
            rs = [r for r in lruns if r["tag"].startswith(c["tag"]) and r["where"] == "laptop"]
            run = next((r for r in rs if r["status"] == "running"), None)
            if run:
                s = run["summary"]
                return "running", {"type": "run", "machine": "laptop", "run": run["name"], "done": s["done"],
                                   "total": run["expected"], "eta_s": run["eta_s"], "current": run["current"],
                                   "success": s["success"], "turns_ok": s["turns_ok"], "turns": s["turns"],
                                   "valid": s["valid"], "calls": s["calls"], "overflows": s["overflows"]}
            best = max(rs, key=lambda r: r["summary"]["done"], default=None)
            if best and best["summary"]["done"] >= c.get("min", 1):
                s = best["summary"]
                return "done", {"type": "result", "run": best["name"], "success": s["success"], "sessions": s["done"],
                                "turns_ok": s["turns_ok"], "turns": s["turns"], "overflows": s["overflows"]}
            return ("partial" if best else "pending"), None
        if k == "pi_run":
            rs = [r for r in pruns if r["name"].startswith(c["tag"])]
            rs += [{"name": r["name"], "done": r["summary"]["done"], "mtime": r["mtime"], "expected": r["expected"]}
                   for r in lruns if r["where"] == "pi" and r["name"].startswith(c["tag"])]
            if not rs:
                return "pending", None
            best = max(rs, key=lambda r: r["done"])
            newest = max(rs, key=lambda r: r["mtime"])
            if pi.get("busy") and time.time() - newest["mtime"] < 1800 and best["done"] < c.get("min", 1):
                return "running", {"type": "run", "machine": "pi", "run": newest["name"], "done": newest["done"],
                                   "total": newest.get("expected"), "current": (pi.get("newest_run") or {}).get("last_step")}
            return ("done" if best["done"] >= c.get("min", 1) else "partial"), None
        if k == "pi_bench":
            tags = c["tags"]
            have = [t for t in tags if t in pbench]
            cur = next(((q, it) for q, it in qitems if it["tag"] in tags and it["status"] == "running"), None)
            if cur:
                q, it = cur
                done = sum(1 for _, i in qitems if i["tag"] in tags and i["status"] == "done")
                return "running", {"type": "bench", "machine": "pi", "done": done, "total": len(tags), "now": it["tag"],
                                   "tests_done": it.get("bench_lines") or 0, "tests": it.get("tests"),
                                   "queue": q["file"], "log_age": time.time() - q["mtime"]}
            if len(have) == len(tags):
                return "done", None
            return ("partial" if have else "pending"), None
        if k == "pi_queue":   # a night script of harness runs: live per-run progress and the decisions it made
            q = next((q for q in (pi.get("queues") or []) if os.path.basename(q["file"]).startswith(c["queue"])), None)
            if not q:
                return "pending", None
            its = q["items"]
            live = {"type": "queue", "machine": "pi", "queue": q["file"], "finished": q["finished"],
                    "log_age": time.time() - q["mtime"], "decisions": q.get("decisions", []),
                    "runs": [{k2: i.get(k2) for k2 in ("tag", "status", "sessions_done", "sessions_total",
                                                       "current", "last_session")} for i in its]}
            if q["finished"]:
                return "done", live
            if q["active"]:
                return "running", live
            return ("partial" if any(i["status"] != "pending" for i in its) else "pending"), live
        if k == "file":
            return ("done" if glob.glob(os.path.join(ROOT, c["glob"])) else "pending"), None
        if k == "lineage":
            return ("done" if c["contains"] in lineage_text else "pending"), None
        return "pending", None

    for it in plan.get("items", []):
        res = [check(c) for c in it.get("checks", [])]
        sts = [r[0] for r in res]
        live = [r[1] for r in res if r[1]]
        if not res:
            it["auto_status"] = it.get("status", "pending")
        elif all(x == "done" for x in sts):
            it["auto_status"] = "done"
        elif "running" in sts:
            it["auto_status"] = "running"
        elif any(x in ("done", "partial") for x in sts):
            it["auto_status"] = "partial"
        else:
            it["auto_status"] = "pending"
        it["live"] = next((l for l in live if l.get("type") in ("queue", "run", "bench")), None) or (live[0] if live else None)
    return plan


# ----------------------------------------------------------------------------- loops
def laptop_loop():
    while True:
        try:
            lap = collect_laptop()
            git = collect_git()
            lin = md_tables(os.path.join(ROOT, "results", "lineage.md"))
            with open(os.path.join(HERE, "plan.json"), encoding="utf-8") as f:
                plan = json.load(f)
            with LOCK:
                STATE["laptop"], STATE["git"], STATE["lineage"] = lap, git, lin
                STATE["plan"] = eval_plan(plan, lap, STATE["pi"])
                STATE["plan_error"] = None
        except Exception as e:  # noqa: BLE001
            with LOCK:
                STATE["plan_error"] = repr(e)
        time.sleep(LAPTOP_EVERY)


def pi_loop():
    while True:
        try:
            pi = collect_pi()
        except Exception as e:  # noqa: BLE001
            pi = {"ok": False, "error": repr(e), "t": time.time()}
        with LOCK:
            if not pi.get("ok") and STATE["pi"].get("ok"):
                last = dict(STATE["pi"]); last["stale"] = True; last["error"] = pi["error"]; last["t_fail"] = pi["t"]
                STATE["pi"] = last
            else:
                STATE["pi"] = pi
            nxt = PI_EVERY_BUSY if pi.get("busy") else PI_EVERY_IDLE
            STATE["pi_next"] = time.time() + nxt
        time.sleep(nxt)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/api/state"):
            with LOCK:
                st = dict(STATE)
                st["lineage"] = {k: v for k, v in st.get("lineage", {}).items() if k != "text"}
                body = json.dumps(st, default=str).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        pages = {"/": "story.html", "/story": "story.html", "/status": "index.html", "/index.html": "index.html"}
        page = pages.get(self.path.split("?")[0].split("#")[0])
        if page:
            with open(os.path.join(HERE, page), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


if __name__ == "__main__":
    threading.Thread(target=pi_loop, daemon=True).start()
    threading.Thread(target=laptop_loop, daemon=True).start()
    print(f"dashboard on http://127.0.0.1:{PORT}  (repo {ROOT}, Pi {PI_HOST})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
