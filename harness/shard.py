#!/usr/bin/env python3
"""Run one split as N parallel harness.run processes (one llama-server each), then merge the logs.

Host accuracy runs only: on the Pi, latency/energy must come from a single unshared run.
Each shard is an ordinary harness.run with the same settings, its own port and a subset of the tasks,
so every task still gets its own session on a server with the same threads/ctx/flags. Whether that
changes any generated token is checked, not assumed (cache reuse between tasks depends on task order).

  py -3 -m harness.shard --split dev --shards 3 --tag s5b32-dev-host --balance-from results/runs/s5a-compact-dev-host_20261216_133524 -- \
      --server-bin external/llama-win/llama-server.exe --model models/Qwen3-1.7B-Q8_0.gguf --ctx 16384 --threads 4 \
      --cache-prompt --append-prompt --server-args "--cache-ram 0" --compact-outputs --compact-lists 32

Output: results/runs/<tag>_<ts>/shard<k>/ (each a normal run dir) plus merged sessions.jsonl / steps.jsonl
in the parent, in split order. Re-run with --out <parent> to resume unfinished shards.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import bfcl

ROOT = Path(__file__).resolve().parent.parent


def assign(ids, n, costs):
    """Longest-first greedy onto the least-loaded shard (known costs); unknown tasks round-robin."""
    shards = [[] for _ in range(n)]
    load = [0.0] * n
    known = sorted((i for i in ids if i in costs), key=lambda i: -costs[i])
    for i in known:
        k = load.index(min(load))
        shards[k].append(i)
        load[k] += costs[i]
    for j, i in enumerate(i for i in ids if i not in costs):
        shards[j % n].append(i)
    order = {i: p for p, i in enumerate(ids)}
    return [sorted(s, key=order.get) for s in shards], load


def read_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def main():
    argv = sys.argv[1:]
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--tag", default="sharded")
    ap.add_argument("--port-base", type=int, default=8090)
    ap.add_argument("--out", type=Path, help="existing parent dir = resume")
    ap.add_argument("--balance-from", type=Path, help="earlier run dir; its wall_s per task balances the shards")
    cfg = ap.parse_args(argv)
    for bad in ("--split", "--out", "--port", "--tag", "--url"):
        if bad in passthrough:
            ap.error(f"{bad} is set per shard; don't pass it after --")

    ids = [t["id"] for t in bfcl.load_tasks(cfg.split)]
    costs = {s["task"]: s["wall_s"] for s in read_jsonl(cfg.balance_from / "sessions.jsonl")} if cfg.balance_from else {}
    groups, load = assign(ids, cfg.shards, costs)
    out = cfg.out or ROOT / "results/runs" / f"{cfg.tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "shards.json").write_text(json.dumps({"split": cfg.split, "groups": groups, "est_wall_s": load,
                                                 "passthrough": passthrough}, indent=2), encoding="utf-8")

    procs = []
    for k, g in enumerate(groups):
        if not g:
            continue
        d = out / f"shard{k}"
        d.mkdir(exist_ok=True)
        cmd = [sys.executable, "-m", "harness.run", "--split", ",".join(g), "--out", str(d),
               "--port", str(cfg.port_base + k), *passthrough]
        print(f"shard{k}: {len(g)} tasks, est {load[k] / 60:.0f} min -> {d}", flush=True)
        procs.append((k, subprocess.Popen(cmd, cwd=ROOT, stdout=open(d / "console.log", "a", encoding="utf-8"),
                                          stderr=subprocess.STDOUT)))
    rc = {k: p.wait() for k, p in procs}
    print("exit codes:", rc)

    order = {i: p for p, i in enumerate(ids)}
    sessions, steps = [], []
    for k in range(len(groups)):
        sessions += read_jsonl(out / f"shard{k}" / "sessions.jsonl")
        steps += read_jsonl(out / f"shard{k}" / "steps.jsonl")
    sessions.sort(key=lambda s: order.get(s["task"], 1e9))
    steps.sort(key=lambda s: (order.get(s["task"], 1e9), s["t_start"]))
    for name, rows in (("sessions.jsonl", sessions), ("steps.jsonl", steps)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    missing = [i for i in ids if i not in {s["task"] for s in sessions}]
    print(f"merged {len(sessions)}/{len(ids)} sessions into {out}" + (f"; missing {missing}" if missing else ""))
    sys.exit(1 if missing or any(rc.values()) else 0)


if __name__ == "__main__":
    main()
