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
