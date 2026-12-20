# pi/ — measurement-box scripts (Raspberry Pi 5, 8 GB)

Stdlib Python 3 + bash only. Optional: `sudo apt install time` (peak RSS in bench runs).

| Script | Purpose |
|---|---|
| `check_setup.py` | Sanity gate + env capture: board, 64-bit OS, page size, RAM, swap, NEON/dotprod present & i8mm/SVE/BF16 absent, governor, `get_throttled`, idle temp, PSU current limit (5000 mA), EXT5V voltage, fan, model storage type (SD/NVMe/USB), background load, llama.cpp commit + CMake flags. Exits 1 on any FAIL. |
| `power_logger.py` | `log`: samples Σ V×I over PMIC rails (`vcgencmd pmic_read_adc`), temp, throttle bits → JSONL. `integrate`: trapezoidal energy over wall-clock windows. `idle`: idle-power baseline. |
| `cpu-performance.service` | systemd oneshot that sets all cores to the `performance` governor at every boot (default resets to `ondemand`). Install steps are in the file's header. |
| `run_llama_bench.sh` | Gate → cooldown → power-logged `llama-bench` at several context depths → `results/bench/<tag>_<ts>/` with env, manifest, raw JSONL, energy summary. |

Typical session:
```bash
python3 pi/check_setup.py --fix-governor --models-dir ~/models --llama-dir ~/Project/llama.cpp
python3 pi/power_logger.py idle --duration 60          # note p_w for --idle-w
pi/run_llama_bench.sh -m ~/models/Qwen3-1.7B-BF16.gguf --tag baseline
```

Notes
- PMIC-rail power excludes the 5 V USB/fan passthrough and PMIC losses → under-reads wall power; consistent across runs, label it "PMIC-rail power".
- The logger spawns `vcgencmd` ~5×/s; it costs a little CPU on the same cores. Use the same interval for every lineage step.
- `-d 15360` (default max depth) on BF16 is slow (each rep re-fills the depth). Cut `-r` or the depth list for quick checks.
- A run with `get_throttled != 0x0` is flagged in `manifest.json`; don't use it for lineage numbers.
