# Live project dashboard

```
py -3 dashboard/server.py        # http://127.0.0.1:8765  (or double-click start_dashboard.cmd)
```

Stdlib-only Python server + one HTML page that refreshes every 5 s.

- **Laptop** (every 8 s): every folder in `results/runs` (sessions/steps/oracle files), running `harness.*` and
  `llama-server` processes with progress and ETA, git state, tables in `results/lineage.md`, `dashboard/plan.json`.
- **Pi** (ssh `ai624-grp1@ai624-grp1-pi`, BatchMode; every 30 s idle, 60 s while llama-bench / llama-server /
  harness runs): tmux, top processes, temp, `get_throttled`, PMIC power, governor, fan, run and bench folders,
  `results/night*.log` queue progress parsed against `pi/night*.sh`, finished llama-bench results (fetched once).
  Only shell builtins + `vcgencmd` run on the Pi, no Python, so measurements are not disturbed.
- **Plan** (`plan.json`): milestones with automatic checks (`laptop_run`, `pi_run`, `pi_bench`, `file`, `lineage`).
  Edit it to add steps; the page picks changes up on the next poll. Set `PI_HOST` / `DASH_PORT` env vars to override.

# Live demo dashboard (Task 8)

```
py -3 dashboard/live_server.py   # http://127.0.0.1:8770  (or double-click start_live.cmd)
```

Pick a task, press Run: the laptop runs `python3 -u -m harness.live --task <id> --power` on the Pi over ssh and relays
its events to the page. The session is the same as `harness/demo.py` (final stack S11 + H3 + H1 + H6 + H10), except that
requests stream so tokens and prefill progress show up live. The page shows:

- RAM: llama-server's anonymous memory (KV cache + compute buffers), the mmapped weights, the rest of the OS, free.
- KV cache: tokens held out of n_ctx, split into the restored system prompt, cached history, the new tokens being
  prefilled, and the tokens being generated.
- Prefill / decode speed, PMIC power, energy since the session started, temperature, `get_throttled`.
- Every model request: the prompt with the cached part greyed out and the new part highlighted, the reply as it
  decodes, each tool call with its validity and whether it matches the answer key, and how much of the tool output
  was filtered. When the session ends: official per-turn ✓/✗, session success, wall time, energy, cold/warm time to first call.

Targets: **Pi** (needs `harness/live.py` on the Pi: `scp harness/live.py ai624-grp1@ai624-grp1-pi:ai624-grp1-a1/harness/`),
**Laptop rehearsal** (Vulkan build), **Replay** (any run recorded in `dashboard/recordings/`, at 1×/2×/4×: a fallback if
the Pi or the network fails on stage). Stop sends SIGTERM to the harness on the Pi, which stops llama-server and the power logger.
Header chips check the Pi before a run: reachable, governor, throttling, temperature, free RAM, idle, `harness.live` present.
