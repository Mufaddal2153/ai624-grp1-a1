#!/usr/bin/env python3
"""Pareto plots for the lineage (spec: "the full per-change metric table with Pareto plots").

Each point is one lineage step:
  x = Pi energy (or wall time) on the baseline's 5 Pi tasks (101, 111, 113, 120, 130), the only task set measured
      on the Pi for every step (the 7-task and full-split runs contain these 5; only those 5 are summed);
  y = turn accuracy on the frozen 15-task test split, measured on the laptop with the same weights and client
      (Pi and host agree turn for turn on every spot-checked pair, results/lineage.md).
Writes results/plots/pareto_energy.png, pareto_wall.png and pareto_points.csv, and prints energy per correct turn.

  PYTHONIOENCODING=utf-8 py -3 analysis/pareto.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/runs"
OUT = ROOT / "results/plots"
FIVE = ["multi_turn_long_context_101", "multi_turn_long_context_111", "multi_turn_long_context_113",
        "multi_turn_long_context_120", "multi_turn_long_context_130"]

# (id, label, Pi run dirs, host test run, status)
POINTS = [
    ("S0", "Baseline: BF16, stateless", ["baseline-bf16_20261123_212743", "baseline-bf16-t130_20261127_003535"],
     "baseline-bf16-host_20261122_012100", "baseline"),
    ("S1", "F16 weights", ["f16_p2"], "f16-host_20261205_133749", "kept"),
    ("S2", "Prompt caching", ["f16-cache_p2"], "f16-cache-host_p2", "kept"),
    ("S3", "Q8_0 weights", ["q8-cache_p2"], "q8-0-host_p2", "kept"),
    ("S2a", "Append-only prompts", ["q8-cache-append_p2"], "q8-cache-append-host_p2", "kept"),
    ("S4", "3 threads", ["s4-t3_n1"], "q8-cache-append-host_p2", "kept"),
    ("S4b", "Flash attention off", ["s4b-fa0_n1"], "q8-cache-append-host_p2", "kept"),
    ("S5a", "Numeric compaction", ["s5a_n1"], "s5a-compact-test-host_20261216_145518", "kept"),
    ("S5b", "List cap 32", ["s5b32_n1"], "s5b32-gpu-test-host_20261216_211102", "kept"),
    ("S8", "q8_0 K cache", ["s8-ctkq8_n2"], "s5b32-gpu-test-host_20261216_211102", "kept"),
    ("S7", "Q4_K_M weights", ["s7-q4km-plain_n2"], "s7-q4km-plain-test-host_20261217_070319", "discarded"),
    ("S10", "Answer cap 48", ["s10-cap48_n2"], "s10-cap48-test-host_20261217_091921", "kept"),
    ("S11", "N-gram speculative decoding", ["s11-ngram_n2"], "s11-ngram-test-host_20261217_093356", "kept"),
    ("H3", "Prose cap 160", ["h3-cap160_n3"], "h3-test-host_20261217_151236", "kept"),
    ("H1", "Text dedup", ["h13-cap160-dedup_n3"], "h13-test-host_20261217_155407", "kept"),
    ("H6", "System-prompt KV snapshot", ["h6-snapshot_n4"], "h6-test-host_20261219_210451", "kept"),
    ("H10", "Cap continues prose-then-call", ["h10-anywhere_n4"], "h10-test-host_20261220_005702", "kept"),
]


def load(d):
    return [json.loads(l) for l in (RUNS / d / "sessions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def turns(rows):
    ok = sum(1 for r in rows for p in r["per_turn_correct"] if p)
    n = sum(1 for r in rows for p in r["per_turn_correct"] if p is not None)
    return ok, n


def point(pid, label, pi_dirs, host, status):
    pi = {}
    for d in pi_dirs:
        for r in load(d):
            pi[r["task"]] = r
    five = [pi[t] for t in FIVE]
    ok5, n5 = turns(five)
    okh, nh = turns(load(host))
    e_kj = sum(r["energy"]["energy_j"] for r in five) / 1000
    return dict(id=pid, label=label, status=status, energy_kj=round(e_kj, 2), wall_s=round(sum(r["wall_s"] for r in five), 1),
                pi_turns_ok=ok5, pi_turns=n5, host_turns_ok=okh, host_turns=nh, host_acc=round(okh / nh, 4),
                kj_per_correct_pi_turn=round(e_kj / ok5, 3) if ok5 else None, pi_runs=" ".join(pi_dirs), host_run=host)


def frontier(pts, xkey):
    """Non-dominated points: no other point has lower-or-equal x and higher-or-equal accuracy (one strictly)."""
    out = []
    for p in pts:
        if not any(q is not p and q[xkey] <= p[xkey] and q["host_acc"] >= p["host_acc"]
                   and (q[xkey] < p[xkey] or q["host_acc"] > p["host_acc"]) for q in pts):
            out.append(p)
    return sorted(out, key=lambda p: p[xkey])


LINEAGE_PATH = ["S0", "S1", "S2", "S3", "S2a", "S4", "S4b", "S5a", "S5b", "S8", "S10", "S11", "H3", "H1", "H6", "H10"]


def label_offsets(pts, xkey):
    """Stagger labels of points that share an accuracy level and sit close on the log x axis."""
    import math
    off, levels = {}, {}
    for p in pts:
        levels.setdefault(p["host_acc"], []).append(p)
    for row in levels.values():
        row.sort(key=lambda p: p[xkey])
        last, k = None, 0
        for p in row:
            k = k + 1 if last is not None and math.log10(p[xkey]) - math.log10(last) < 0.06 else 0
            sign = 1 if k % 2 == 0 else -1
            off[p["id"]] = (4, sign * (14 + 15 * (k // 2)))
            last = p[xkey]
    return off


def plot(pts, xkey, xlabel, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEXT, TEXT2, GRID, SURF, PATH = "#191919", "#666666", "#e6e6e6", "#ffffff", "#9c9c9c"
    KEPT, DISC = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated reference palette)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(11, 6.4), dpi=160)
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2)
    by = {p["id"]: p for p in pts}
    path_pts = [by[i] for i in LINEAGE_PATH]
    ax.plot([p[xkey] for p in path_pts], [100 * p["host_acc"] for p in path_pts], color=PATH, linewidth=1.2,
            zorder=1, label="Lineage path (step order)")
    ax.plot([by["S8"][xkey], by["S7"][xkey]], [100 * by["S8"]["host_acc"], 100 * by["S7"]["host_acc"]], color=PATH,
            linewidth=1.2, linestyle=(0, (3, 3)), zorder=1)
    fr = frontier(pts, xkey)
    ax.scatter([p[xkey] for p in fr], [100 * p["host_acc"] for p in fr], s=260, facecolors="none", edgecolors=KEPT,
               linewidths=2, zorder=2, label="Pareto-optimal")
    for status, color, marker, name in (("kept", KEPT, "o", "Kept step"), ("baseline", TEXT, "s", "Baseline"),
                                        ("discarded", DISC, "D", "Discarded step")):
        sel = [p for p in pts if p["status"] == status]
        ax.scatter([p[xkey] for p in sel], [100 * p["host_acc"] for p in sel], s=70, color=color, marker=marker,
                   edgecolors=SURF, linewidths=2, zorder=3, label=name)
    for p in pts:
        dx, dy = label_offsets(pts, xkey)[p["id"]]
        ax.annotate(p["id"], (p[xkey], 100 * p["host_acc"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9.5, color=TEXT, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color="#bdbdbd", linewidth=0.8, shrinkA=0, shrinkB=4))
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel("Turn accuracy, frozen test split (%)", color=TEXT2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=13, pad=26)
    ax.text(0, 1.025, "Up and to the left is better. Each point is one change applied on top of the last kept step.",
            transform=ax.transAxes, color=TEXT2, fontsize=9.5)
    ax.set_ylim(30, 72)
    ax.legend(loc="upper right", frameon=False, labelcolor=TEXT, fontsize=9.5)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo, hi = min(p[xkey] for p in pts), max(p[xkey] for p in pts)
    ticks = [v for v in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
             if lo / 1.5 <= v <= hi * 1.5]
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(lo / 1.3, hi * 1.6)
    fig.text(0.01, 0.012, "x: Raspberry Pi 5, summed over the baseline's 5 test tasks (101, 111, 113, 120, 130).  "
             "y: all 15 test tasks (71 turns), same weights and client, laptop.\n"
             "Pi and laptop agree turn for turn on every spot check. "
             "Discarded without a Pi run (not shown): S9/S9b LoRA (39-40/71), H1+H2 (dev split).\n"
             "H6 and H10 score the same as H1; they sit to its right because task 120 took a longer route on the Pi.",
             color=TEXT2, fontsize=8.3)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def main():
    pts = [point(*p) for p in POINTS]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pareto_points.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pts[0]))
        w.writeheader(); w.writerows(pts)
    for p in pts:
        print(f"{p['id']:4} {p['energy_kj']:8.2f} kJ {p['wall_s']:9.1f} s  host {p['host_turns_ok']}/{p['host_turns']}"
              f"  pi5 {p['pi_turns_ok']}/{p['pi_turns']}  {p['kj_per_correct_pi_turn']} kJ/correct turn  {p['status']}")
    if "--no-plot" in sys.argv:
        return
    plot(pts, "energy_kj", "Pi energy, kJ (log scale)", "Energy vs accuracy across the lineage",
         OUT / "pareto_energy.png")
    plot(pts, "wall_s", "Pi wall time, s (log scale)", "Wall time vs accuracy across the lineage",
         OUT / "pareto_wall.png")
    print("wrote", OUT / "pareto_energy.png", OUT / "pareto_wall.png")


if __name__ == "__main__":
    main()
