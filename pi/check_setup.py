#!/usr/bin/env python3
"""Pi 5 measurement-box sanity checks + environment capture.

Run before every measurement session. Exits non-zero if any FAIL check trips, so
benchmark runners can refuse to produce numbers on a misconfigured box.

    python3 pi/check_setup.py                         # print report
    python3 pi/check_setup.py --json results/env/x.json --models-dir ~/models --llama-dir ~/llama.cpp
    python3 pi/check_setup.py --fix-governor          # sudo-set all cores to 'performance' first

Stdlib only (Pi OS Lite has python3 but nothing else guaranteed).
"""
import argparse
import glob
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time

THROTTLE_BITS = {
    0: "under-voltage now",
    1: "arm freq capped now",
    2: "throttled now",
    3: "soft temp limit now",
    16: "under-voltage occurred",
    17: "arm freq capping occurred",
    18: "throttling occurred",
    19: "soft temp limit occurred",
}

results = []  # (status, name, detail)
env = {}


def check(status, name, detail=""):
    results.append((status, name, detail))


def sh(cmd, timeout=10):
    try:
        out = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="replace").strip("\x00\n ")
    except OSError:
        return None


def decode_throttled(value):
    return [msg for bit, msg in THROTTLE_BITS.items() if value & (1 << bit)]


def check_platform():
    model = read("/proc/device-tree/model") or "unknown"
    env["board"] = model
    check("PASS" if "Raspberry Pi 5" in model else "FAIL", "board", model)

    env["os"] = dict(re.findall(r'^(\w+)="?([^"\n]*)"?', read("/etc/os-release") or "", re.M)).get("PRETTY_NAME")
    env["kernel"] = platform.release()
    env["arch"] = platform.machine()
    env["userland_bits"] = sh("getconf LONG_BIT")
    env["page_size"] = sh("getconf PAGESIZE")  # Pi 5 kernel defaults to 16K pages; affects mmap/RSS numbers
    ok = env["arch"] == "aarch64" and env["userland_bits"] == "64"
    check("PASS" if ok else "FAIL", "64-bit OS", f"{env['os']} / {env['arch']} / {env['userland_bits']}-bit userland")

    mem_kb = int(re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo") or "MemTotal: 0").group(1))
    env["mem_total_mib"] = mem_kb // 1024
    check("PASS" if mem_kb > 7.5 * 1024 * 1024 else "FAIL", "RAM", f"{mem_kb // 1024} MiB")

    swaps = (read("/proc/swaps") or "").splitlines()[1:]
    env["swap"] = [s.split()[0] for s in swaps]
    check("WARN" if swaps else "PASS", "swap", ", ".join(env["swap"]) or "none (peak-memory numbers are clean)")


def check_cpu():
    cpuinfo = read("/proc/cpuinfo") or ""
    feats = set((re.search(r"^Features\s*:\s*(.*)$", cpuinfo, re.M) or [None, ""])[1].split())
    env["cpu_features"] = sorted(feats)
    missing = {"asimd", "asimddp", "asimdhp", "fphp"} - feats
    check("FAIL" if missing else "PASS", "NEON/dotprod/fp16", f"missing: {sorted(missing)}" if missing else "present")
    # Expected absent on Cortex-A76; if any show up we're on the wrong hardware assumption.
    present = sorted({"i8mm", "sve", "bf16"} & feats)
    check("WARN" if present else "PASS", "i8mm/SVE/BF16 absent", f"unexpectedly present: {present}" if present else "as expected (A76)")


def check_governor(fix):
    cpus = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq"))
    if fix:
        for c in cpus:
            if read(f"{c}/scaling_governor") == "performance":
                continue
            # sudo -n: never prompt. Without it, sudo asks for a password on the terminal (e.g. inside tmux)
            # and the whole unattended queue hangs (Night 0, 2026-12-16, lost ~9 h this way).
            subprocess.run(["sudo", "-n", "tee", f"{c}/scaling_governor"], input="performance", text=True,
                           capture_output=True)
    govs = {os.path.basename(os.path.dirname(c)): read(f"{c}/scaling_governor") for c in cpus}
    env["governor"] = govs
    env["cpu_max_khz"] = read(cpus[0] + "/cpuinfo_max_freq") if cpus else None
    env["cpu_cur_khz"] = {os.path.basename(os.path.dirname(c)): read(f"{c}/scaling_cur_freq") for c in cpus}
    ok = govs and all(g == "performance" for g in govs.values())
    check("PASS" if ok else "FAIL", "governor", f"{set(govs.values())} (use --fix-governor for 'performance')")


def check_power_thermal():
    if not shutil.which("vcgencmd"):
        check("FAIL", "vcgencmd", "not found")
        return
    m = re.search(r"0x([0-9a-fA-F]+)", sh("vcgencmd get_throttled") or "")
    val = int(m.group(1), 16) if m else -1
    env["throttled"] = hex(val) if val >= 0 else None
    check("PASS" if val == 0 else "FAIL", "get_throttled", "0x0" if val == 0 else f"{env['throttled']}: {decode_throttled(val)}")

    t = re.search(r"([\d.]+)", sh("vcgencmd measure_temp") or "")
    env["temp_c"] = float(t.group(1)) if t else None
    if env["temp_c"] is not None:
        check("PASS" if env["temp_c"] < 60 else "WARN", "idle temp", f"{env['temp_c']:.1f} C")

    # PSU: firmware publishes negotiated current limit; the official 27 W PSU gives 5000 mA.
    raw = None
    try:
        with open("/proc/device-tree/chosen/power/max_current", "rb") as f:
            raw = int.from_bytes(f.read(4), "big")
    except OSError:
        pass
    env["psu_max_current_ma"] = raw
    check("PASS" if raw == 5000 else "WARN", "PSU current limit",
          f"{raw} mA" + ("" if raw == 5000 else " (expected 5000 with 27 W PSU)"))

    adc = sh("vcgencmd pmic_read_adc") or ""
    v = re.search(r"EXT5V_V\s+volt\(\d+\)=([\d.]+)V", adc)
    env["ext5v_v"] = float(v.group(1)) if v else None
    if v:
        check("PASS" if float(v.group(1)) >= 4.9 else "WARN", "EXT5V input", f"{float(v.group(1)):.3f} V")
    else:
        check("FAIL", "pmic_read_adc", "no EXT5V_V reading (power logger will not work)")


def check_fan():
    fan = None
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        if read(f"{d}/name") == "pwmfan":
            fan = d
    if not fan:
        check("FAIL", "fan", "no pwmfan hwmon device (active cooler not detected)")
        return
    rpm, pwm = read(f"{fan}/fan1_input"), read(f"{fan}/pwm1")
    env["fan"] = {"rpm": rpm, "pwm": pwm}
    # Fan sits at 0 RPM, pwm 0 below ~50 C by default, so 0 RPM is only suspicious when it is being driven.
    if rpm == "0" and pwm not in (None, "0"):
        check("WARN", "fan", f"0 RPM while driven at pwm {pwm}: speed signal missing or fan stalled; confirm airflow")
    else:
        check("PASS", "fan", f"{rpm} RPM, pwm {pwm}")


def check_storage(models_dir):
    if not models_dir:
        check("WARN", "model storage", "no --models-dir given; storage type not recorded")
        return
    models_dir = os.path.expanduser(models_dir)
    src = sh(["findmnt", "-no", "SOURCE", "--target", models_dir])
    kind = "unknown"
    if src:
        if "mmcblk" in src:
            kind = "sd"
        elif "nvme" in src:
            kind = "nvme"
        elif re.search(r"/dev/sd", src):
            kind = "usb"
    env["model_storage"] = {"dir": models_dir, "device": src, "type": kind}
    check("PASS" if src else "WARN", "model storage", f"{models_dir} on {src} ({kind}) -- affects cold start")


def check_background():
    load1 = os.getloadavg()[0]
    env["loadavg_1m"] = load1
    check("PASS" if load1 < 0.5 else "WARN", "idle load", f"loadavg 1m = {load1:.2f}")
    heavy = sh("pgrep -a -f 'claude|node |code-server|llama-server|llama-bench'") or ""
    heavy = [l for l in heavy.splitlines() if "pgrep" not in l]  # drop the sh -c wrapper matching itself
    check("WARN" if heavy else "PASS", "background procs", "; ".join(heavy) or "none")


def check_llama(llama_dir):
    if not llama_dir:
        return
    llama_dir = os.path.expanduser(llama_dir)
    info = {
        "commit": sh(["git", "-C", llama_dir, "rev-parse", "HEAD"]),
        "dirty": bool(sh(["git", "-C", llama_dir, "status", "--porcelain", "--untracked-files=no"])),
        # strip credentials embedded in remote URLs before writing to results/
        "remote": re.sub(r"//[^@/]+@", "//", sh(["git", "-C", llama_dir, "remote", "get-url", "origin"]) or ""),
    }
    cache = read(os.path.join(llama_dir, "build", "CMakeCache.txt")) or ""
    info["cmake"] = dict(re.findall(
        r"^((?:GGML|LLAMA|CMAKE_BUILD_TYPE|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|CMAKE_C_COMPILER)[A-Z0-9_]*):\w+=(.*)$", cache, re.M))
    info["compiler"] = (sh(["cc", "--version"]) or "").splitlines()[0:1]
    env["llama_cpp"] = info
    check("PASS" if info["commit"] and not info["dirty"] else "WARN", "llama.cpp",
          f"{(info['commit'] or '?')[:12]}{' (dirty)' if info['dirty'] else ''}, build type {info['cmake'].get('CMAKE_BUILD_TYPE', '?')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="write environment + check results to this file")
    ap.add_argument("--models-dir", help="directory holding GGUF files (records storage type)")
    ap.add_argument("--llama-dir", help="llama.cpp checkout (records commit + build flags)")
    ap.add_argument("--fix-governor", action="store_true", help="set all cores to 'performance' via sudo")
    args = ap.parse_args()

    env["host"] = socket.gethostname()
    env["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    check_platform()
    check_cpu()
    check_governor(args.fix_governor)
    check_power_thermal()
    check_fan()
    check_storage(args.models_dir)
    check_background()
    check_llama(args.llama_dir)

    for status, name, detail in results:
        print(f"[{status:4}] {name:22} {detail}")
    n_fail = sum(s == "FAIL" for s, _, _ in results)
    print(f"\n{n_fail} FAIL, {sum(s == 'WARN' for s, _, _ in results)} WARN")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        env["checks"] = [{"status": s, "name": n, "detail": d} for s, n, d in results]
        with open(args.json, "w") as f:
            json.dump(env, f, indent=2)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
