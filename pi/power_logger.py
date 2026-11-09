#!/usr/bin/env python3
"""Pi 5 power / thermal logger and energy integrator.

Runs as a separate process next to the workload. Every sample sums V*I over all
PMIC rails reported by `vcgencmd pmic_read_adc`; temperature comes from sysfs
(cheap) and `vcgencmd get_throttled` is polled about once per second.

    # log until SIGINT/SIGTERM (or --duration seconds)
    python3 pi/power_logger.py log --out results/power/run1.jsonl --interval 0.2

    # integrate energy over [t_start, t_end] (wall-clock epoch seconds)
    python3 pi/power_logger.py integrate results/power/run1.jsonl --start 1793500000.0 --end 1793500123.4

    # integrate many windows at once: JSONL with {"label", "t_start", "t_end"} per line
    python3 pi/power_logger.py integrate results/power/run1.jsonl --windows windows.jsonl

Caveat: the PMIC rail sum excludes the 5 V passthrough to USB/fan and PMIC
conversion losses, so it underestimates wall power. It is consistent across runs,
which is what the lineage comparisons need; report it as "PMIC-rail power".

Output line per sample:
    {"t": wall_epoch, "tm": monotonic, "p_w": total, "ext5v_v": .., "temp_c": .., "throttled": int, ["rails": {...}]}
"""
import argparse
import json
import re
import signal
import subprocess
import sys
import time

ADC_RE = re.compile(r"^\s*(\S+?)_([AV])\s+(?:current|volt)\(\d+\)=([\d.]+)[AV]", re.M)
THROTTLE_NOW_MASK = 0xF  # bits 0-3: under-voltage / freq cap / throttled / soft temp limit, right now


def read_rails():
    out = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True).stdout
    amps, volts = {}, {}
    for name, kind, val in ADC_RE.findall(out):
        (amps if kind == "A" else volts)[name] = float(val)
    rails = {n: volts[n] * amps[n] for n in amps if n in volts}
    return rails, volts.get("EXT5V")


def read_temp():
    with open("/sys/class/thermal/thermal_zone0/temp") as f:
        return int(f.read()) / 1000.0


def read_throttled():
    out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout
    m = re.search(r"0x([0-9a-fA-F]+)", out)
    return int(m.group(1), 16) if m else -1


def cmd_log(args):
    stop = False

    def handler(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)

    out = open(args.out, "a", buffering=1) if args.out != "-" else sys.stdout
    t_end = time.monotonic() + args.duration if args.duration else None
    throttled, last_thr = read_throttled(), 0.0
    next_t = time.monotonic()
    while not stop and (t_end is None or time.monotonic() < t_end):
        tm = time.monotonic()
        if tm - last_thr >= 1.0:
            throttled, last_thr = read_throttled(), tm
        rails, ext5v = read_rails()
        rec = {"t": round(time.time(), 4), "tm": round(tm, 4), "p_w": round(sum(rails.values()), 4),
               "ext5v_v": ext5v, "temp_c": read_temp(), "throttled": throttled}
        if args.rails:
            rec["rails"] = {k: round(v, 5) for k, v in rails.items()}
        out.write(json.dumps(rec) + "\n")
        next_t += args.interval
        delay = next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_t = time.monotonic()  # fell behind (vcgencmd slow); don't burst to catch up


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def interp(a, b, t):
    if b["t"] == a["t"]:
        return a["p_w"]
    return a["p_w"] + (b["p_w"] - a["p_w"]) * (t - a["t"]) / (b["t"] - a["t"])


def integrate(samples, t0, t1, idle_w=0.0):
    """Trapezoidal energy over [t0, t1], linearly interpolating at the edges."""
    inside = [s for s in samples if t0 <= s["t"] <= t1]
    before = [s for s in samples if s["t"] < t0]
    after = [s for s in samples if s["t"] > t1]
    pts = []
    if before and inside:
        pts.append((t0, interp(before[-1], inside[0], t0)))
    pts += [(s["t"], s["p_w"]) for s in inside]
    if after and inside:
        pts.append((t1, interp(inside[-1], after[0], t1)))
    if len(pts) < 2:
        return {"error": "fewer than 2 samples in window"}

    energy = sum((tb - ta) * (pa + pb) / 2 for (ta, pa), (tb, pb) in zip(pts, pts[1:]))
    covered = pts[-1][0] - pts[0][0]
    max_gap = max(tb - ta for (ta, _), (tb, _) in zip(pts, pts[1:]))
    thr = 0
    for s in inside:
        thr |= max(s["throttled"], 0)
    temps = [s["temp_c"] for s in inside]
    return {
        "duration_s": round(t1 - t0, 3),
        "covered_s": round(covered, 3),
        "n_samples": len(inside),
        "max_gap_s": round(max_gap, 3),
        "energy_j": round(energy, 3),
        "energy_above_idle_j": round(energy - idle_w * covered, 3) if idle_w else None,
        "mean_w": round(energy / covered, 3) if covered else None,
        "peak_w": round(max(p for _, p in pts), 3),
        "temp_start_c": temps[0],
        "temp_max_c": max(temps),
        "throttled_bits": hex(thr),
        "throttled_now": bool(thr & THROTTLE_NOW_MASK),
    }


def cmd_integrate(args):
    samples = load(args.log)
    if args.windows:
        windows = load(args.windows)
    elif args.start is not None and args.end is not None:
        windows = [{"label": args.label, "t_start": args.start, "t_end": args.end}]
    else:
        windows = [{"label": args.label or "whole_log", "t_start": samples[0]["t"], "t_end": samples[-1]["t"]}]
    for w in windows:
        res = integrate(samples, w["t_start"], w["t_end"], args.idle_w)
        print(json.dumps({"label": w.get("label"), **res}))


def cmd_idle(args):
    """Measure idle power for args.duration seconds; use the result as --idle-w later."""
    samples = []
    t_end = time.monotonic() + args.duration
    while time.monotonic() < t_end:
        rails, _ = read_rails()
        samples.append({"t": time.time(), "p_w": sum(rails.values()), "temp_c": read_temp(), "throttled": 0})
        time.sleep(args.interval)
    print(json.dumps({"label": "idle", **integrate(samples, samples[0]["t"], samples[-1]["t"])}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("log", help="sample power/temp/throttle to JSONL")
    p.add_argument("--out", default="-", help="output JSONL (appended), '-' for stdout")
    p.add_argument("--interval", type=float, default=0.2, help="seconds between samples (default 0.2)")
    p.add_argument("--duration", type=float, help="stop after N seconds (default: until signalled)")
    p.add_argument("--rails", action="store_true", help="also record per-rail power")
    p.set_defaults(fn=cmd_log)

    p = sub.add_parser("integrate", help="energy over time windows of a log")
    p.add_argument("log")
    p.add_argument("--start", type=float, help="window start, wall-clock epoch seconds")
    p.add_argument("--end", type=float, help="window end, wall-clock epoch seconds")
    p.add_argument("--label")
    p.add_argument("--windows", help="JSONL of {label, t_start, t_end}")
    p.add_argument("--idle-w", type=float, default=0.0, help="idle power to subtract for energy_above_idle_j")
    p.set_defaults(fn=cmd_integrate)

    p = sub.add_parser("idle", help="measure idle power")
    p.add_argument("--duration", type=float, default=60)
    p.add_argument("--interval", type=float, default=0.2)
    p.set_defaults(fn=cmd_idle)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
