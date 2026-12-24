"""Figures for the README experiment record -> results/plots/readme_*.png

Run from the repository root:  python analysis/readme_figures.py

Wall time, energy and accuracy per step come from results/plots/pareto_points.csv (written by analysis/pareto.py).
Every other number is copied from the tables of results/lineage.md; the table is named next to each block.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "plots"

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 160})


def style(ax, grid="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def hm(seconds):
    m = seconds / 60
    return f"{int(m // 60)} h {int(round(m % 60))} min" if m >= 60 else f"{m:.1f} min" if m < 20 else f"{m:.0f} min"


HARNESS = {"S2a", "S5a", "S5b", "S10", "H3", "H1", "H6", "H10"}
NAMES = {"S0": "Baseline: BF16, stateless", "S1": "F16 weights", "S2": "Prompt caching", "S3": "Q8_0 weights",
         "S2a": "Append-only prompts", "S4": "3 threads", "S4b": "Flash attention off", "S5a": "Number compaction",
         "S5b": "List cap 32", "S8": "8-bit K cache", "S7": "Q4_K_M weights (rejected)", "S10": "Answer cap 48",
         "S11": "N-gram speculative decoding", "H3": "Prose cap 160", "H1": "Text dedup",
         "H6": "System-prompt KV snapshot", "H10": "Call fix after prose"}


def colour(sid):
    return GREY if sid == "S0" else ORANGE if sid in HARNESS else BLUE


def legend_handles():
    return [Patch(color=GREY, label="Baseline"), Patch(color=BLUE, label="Model and runtime"),
            Patch(color=ORANGE, label="Harness"), Patch(facecolor="white", edgecolor=BLUE, hatch="////", label="Rejected")]


def steps_wall_and_energy(rows):
    for key, name, unit, fmt in (("wall_s", "readme_steps_wall_time.png", "Wall time on the 5 Pi tasks, seconds (log scale)", None),
                                 ("energy_kj", "readme_steps_energy.png", "Energy on the 5 Pi tasks, kJ (log scale)", None)):
        fig, ax = plt.subplots(figsize=(8.6, 5.6))
        style(ax)
        y = range(len(rows))
        for i, r in enumerate(rows):
            v = float(r[key])
            rejected = r["status"] == "discarded"
            ax.barh(i, v, height=0.62, color="white" if rejected else colour(r["id"]),
                    edgecolor=colour(r["id"]) if rejected else "white", hatch="////" if rejected else None, linewidth=0.8)
            acc = f"{r['host_turns_ok']}/71 turns"
            label = f"{hm(v)}  ·  {acc}" if key == "wall_s" else f"{v:,.1f} kJ  ·  {acc}"
            ax.text(v * 1.08, i, label, va="center", fontsize=8, color=INK)
        ax.set_yticks(list(y), [f"{r['id']}  {NAMES[r['id']]}" for r in rows], color=INK)
        ax.invert_yaxis()
        ax.set_xscale("log")
        lo, hi = min(float(r[key]) for r in rows), max(float(r[key]) for r in rows)
        ax.set_xlim(lo / 1.6, hi * 9)
        ax.set_xlabel(unit)
        ax.set_title("Every step, in run order: cost on the Pi and accuracy on the test split")
        ax.legend(handles=legend_handles(), loc="lower right", frameon=False, fontsize=8)
        save(fig, name)


def time_split():
    # lineage.md, "Pi lineage" table: prefill s, decode s (5 Pi tasks). S0 is 64,475 / 1,541 s and is left off the axis.
    data = [("S1", 3180, 758, 3939), ("S2", 433, 756, 1190), ("S3", 497, 738, 1236), ("S2a", 515, 817, 1333),
            ("S4", 529, 780, 1313), ("S4b", 363, 385, 750), ("S5a", 969, 511, 1487), ("S5b", 933, 441, 1377),
            ("S8", 952, 452, 1412), ("S7", 1808, 1392, 3276), ("S10", 977, 389, 1380), ("S11", 952, 253, 1217)]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    style(ax)
    for i, (sid, pre, dec, wall) in enumerate(data):
        ax.barh(i, pre, height=0.62, color=BLUE, edgecolor="white", linewidth=1.2)
        ax.barh(i, dec, left=pre, height=0.62, color=ORANGE, edgecolor="white", linewidth=1.2)
        ax.text(pre + dec + 40, i, f"{wall:,} s wall", va="center", fontsize=8)
    ax.set_yticks(range(len(data)), [f"{d[0]}  {NAMES[d[0]]}" for d in data], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 4500)
    ax.set_xlabel("Seconds on the 5 Pi tasks")
    ax.set_title("Where the time goes after each step (S0 not shown: 64,475 s prefill, 1,541 s decode)")
    ax.legend(handles=[Patch(color=BLUE, label="Prefill"), Patch(color=ORANGE, label="Decode")], loc="lower right",
              frameon=False, fontsize=8)
    save(fig, "readme_time_split.png")


def accuracy():
    # lineage.md, "Host accuracy" and harness test tables: turns /71, sessions /15, overflows, status
    data = [("S0–S4b  16-bit and Q8_0, any caching", 27, 1, 10, "kept"), ("S5a  number compaction", 35, 4, 5, "kept"),
            ("S5b–S8  list cap 32, 8-bit K cache", 45, 5, 1, "kept"), ("S9  LoRA, 2 epochs", 39, 3, 4, "rejected"),
            ("S9b  LoRA, 1 epoch", 40, 4, 0, "rejected"), ("S7  Q4_K_M, plain", 37, 3, 3, "rejected"),
            ("S7  Q4_K_M, imatrix own traces", 39, 5, 3, "rejected"), ("S7  Q4_K_M, imatrix wikitext", 39, 3, 3, "rejected"),
            ("S10–S11  answer cap, n-gram", 45, 5, 1, "kept"), ("H3–H10  prose cap, dedup, snapshot, call fix", 45, 5, 0, "kept")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, gridspec_kw={"width_ratios": [2, 1.1, 1.1]})
    for ax, col, total, title in ((axes[0], 1, 71, "Turns correct, of 71"), (axes[1], 2, 15, "Sessions solved, of 15"),
                                  (axes[2], 3, 15, "Overflowed sessions")):
        style(ax)
        for i, row in enumerate(data):
            rej = row[4] == "rejected"
            ax.barh(i, row[col], height=0.62, color="white" if rej else BLUE, edgecolor=BLUE if rej else "white",
                    hatch="////" if rej else None, linewidth=0.8)
            ax.text(row[col] + total * 0.02, i, str(row[col]), va="center", fontsize=8)
        ax.set_xlim(0, total * 1.12)
        ax.set_title(title)
    axes[0].set_yticks(range(len(data)), [d[0] for d in data], color=INK)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=BLUE, label="Kept"), Patch(facecolor="white", edgecolor=BLUE, hatch="////", label="Rejected")],
               loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.06))
    fig.suptitle("Accuracy on the 15-task test split (laptop, same weights and client), in run order", x=0.02, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "readme_accuracy.png")


def lines(ax, series, xs, labels_at_end=True):
    for (name, ys, colour_, marker) in series:
        ax.plot(xs, ys, color=colour_, marker=marker, linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=1,
                label=name)


def flash_attention():
    # lineage.md, "Night 0: KV-cache type and flash attention" (Q8_0 weights, 4 threads, pp512 / tg128)
    depth = [0, 8.192, 15.36]
    pre = [("Flash attention off, 16-bit K/V", [41.32, 17.68, 10.42], BLUE, "o"),
           ("Flash attention on, 16-bit K/V", [43.70, 17.97, 11.59], ORANGE, "s"),
           ("On, 8-bit K and V", [39.82, 3.41, 1.88], AQUA, "D"), ("On, 8-bit K, 4-bit V", [38.85, 4.51, 2.60], YELLOW, "^")]
    dec = [("Flash attention off, 16-bit K/V", [6.29, 3.57, 2.41], BLUE, "o"),
           ("Flash attention on, 16-bit K/V", [6.26, 1.51, 0.87], ORANGE, "s"),
           ("On, 8-bit K and V", [6.27, 2.32, 1.53], AQUA, "D"), ("On, 8-bit K, 4-bit V", [6.27, 2.86, 1.94], YELLOW, "^")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    for ax, series, title in ((axes[0], pre, "Prefill, tokens per second"), (axes[1], dec, "Decode, tokens per second")):
        style(ax, "y")
        lines(ax, series, depth)
        ax.set_ylim(bottom=0)
        ax.set_xticks(depth, ["0", "8k", "15k"])
        ax.set_xlabel("Tokens already in the context")
        ax.set_title(title)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "readme_flash_attention.png")


def threads():
    # lineage.md, S4 thread table (Q8_0, llama-bench on the Pi)
    names = ["1", "2", "3", "4", "3, pinned"]
    tg0, tg4k, jtok = [7.02, 7.06, 6.82, 6.32, 6.73], [1.51, 2.23, 2.47, 2.49, 2.48], [0.754, 0.846, 0.935, 1.019, 0.931]
    pp4k = [9.16, 18.19, 24.56, 25.15, 24.44]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    for ax, vals, title in ((axes[0], tg0, "Decode tok/s, empty context"), (axes[1], tg4k, "Decode tok/s at 4,096 tokens"),
                            (axes[2], pp4k, "Prefill tok/s at 4,096 tokens"), (axes[3], jtok, "Decode energy, J per token")):
        style(ax, "y")
        ax.bar(range(5), vals, width=0.6, color=[BLUE if n == "3" else "#9dc8f7" for n in names], edgecolor="white")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(5), names, fontsize=8)
        ax.set_ylim(0, max(vals) * 1.16)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Threads")
    fig.tight_layout()
    save(fig, "readme_threads.png")


def decode_by_depth():
    # lineage.md, S7 and S11 notes: decode tok/s by prompt size, all Pi steps
    bins = ["2–4k", "4–6k", "6–8k", "8–10k", "10–12k", "≥12k"]
    x = range(len(bins))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
    for ax, series, title in (
            (axes[0], [("Q8_0 weights (kept)", [4.86, 4.27, 3.81, 3.55, 3.23, 2.78], BLUE, "o"),
                       ("Q4_K_M weights (rejected)", [6.71, 5.81, 4.84, 4.48, 3.97, 3.46], ORANGE, "s")],
             "S7: 4-bit weights decode 24–38% faster per token"),
            (axes[1], [("S10, no speculation", [4.94, 4.47, 3.87, 3.67, 3.15, 2.81], BLUE, "o"),
                       ("S11, n-gram speculation", [5.60, 5.38, 5.55, 6.90, 5.90, 4.92], ORANGE, "s")],
             "S11: speculation helps most in deep contexts")):
        style(ax, "y")
        lines(ax, series, list(x))
        ax.set_xticks(list(x), bins)
        ax.set_xlabel("Prompt tokens at the step")
        ax.set_ylim(0, 7.6)
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_ylabel("Decode tokens per second (Pi)")
    fig.tight_layout()
    save(fig, "readme_decode_by_depth.png")


def full_split():
    # lineage.md, "Full test split on the Pi": prefill s, decode s, wall s, energy kJ (all 15 tasks)
    runs = [("S8", 2104, 3161, 5288, 34.2), ("S11", 1931, 1060, 3025, 20.5), ("S11 + H3 + H1", 689, 1084, 1823, 12.0),
            ("Final: + H6 + H10", 988, 1166, 2225, 14.7)]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
    style(axes[0]); style(axes[1])
    for i, (name, pre, dec, wall, kj) in enumerate(runs):
        axes[0].barh(i, pre / 60, height=0.6, color=BLUE, edgecolor="white", linewidth=1.2)
        axes[0].barh(i, dec / 60, left=pre / 60, height=0.6, color=ORANGE, edgecolor="white", linewidth=1.2)
        axes[0].text(wall / 60 + 1, i, hm(wall), va="center", fontsize=8)
        axes[1].barh(i, kj, height=0.6, color=AQUA, edgecolor="white")
        axes[1].text(kj + 0.6, i, f"{kj} kJ", va="center", fontsize=8)
    axes[0].set_yticks(range(4), [r[0] for r in runs], color=INK)
    axes[1].set_yticks(range(4), [""] * 4)
    for ax in axes:
        ax.invert_yaxis()
    axes[0].set_xlim(0, 105); axes[1].set_xlim(0, 42)
    axes[0].set_xlabel("Minutes"); axes[1].set_xlabel("kJ")
    axes[0].set_title("Wall time, all 15 test tasks on the Pi (45/71 turns in every run)", fontsize=9)
    axes[1].set_title("Energy", fontsize=9)
    axes[0].legend(handles=[Patch(color=BLUE, label="Prefill"), Patch(color=ORANGE, label="Decode")], frameon=False,
                   fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "readme_full_split.png")


def memory():
    # lineage.md, "Pi lineage" table, peak RSS GiB on the 5 Pi tasks; final value from the full-split table
    data = [("S0", 5.67), ("S1", 5.65), ("S2", 5.66), ("S3", 5.13), ("S2a", 5.28), ("S4", 5.28), ("S4b", 5.58), ("S5a", 5.85),
            ("S5b", 5.96), ("S8", 5.55), ("S7", 4.12), ("S10", 5.55), ("S11", 5.56), ("H3+H1", 5.00), ("Final", 5.41)]
    fig, ax = plt.subplots(figsize=(9.4, 3.0))
    style(ax, "y")
    for i, (sid, v) in enumerate(data):
        rej = sid == "S7"
        ax.bar(i, v, width=0.62, color="white" if rej else BLUE, edgecolor=BLUE if rej else "white", hatch="////" if rej else None)
        ax.text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(8, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(data) - 0.5, 7.72, "8 GiB of RAM", ha="right", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(data)), [d[0] for d in data], color=INK, fontsize=8)
    ax.set_ylim(0, 8.6)
    ax.set_ylabel("Peak resident memory, GiB")
    ax.set_title("Peak memory on the Pi after each step (S7 rejected)")
    save(fig, "readme_memory.png")


def baseline():
    # lineage.md, "Microbenchmarks": llama-bench on the Pi, 4 threads, pp128 / tg32
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    depth = ["0", "2,048", "4,096"]
    for ax, title, series in (
            (axes[0], "Prefill, tokens per second", [("BF16", [1.45, 1.44, 1.37], GREY), ("F16", [38.58, 28.69, 23.43], BLUE),
                                                     ("Q8_0", [45.09, 32.54, 25.86], ORANGE)]),
            (axes[1], "Decode, tokens per second", [("BF16", [1.15, 1.03, 0.90], GREY), ("F16", [3.39, 2.54, 1.86], BLUE),
                                                    ("Q8_0", [6.33, 3.85, 2.51], ORANGE)])):
        style(ax, "y")
        for k, (name, vals, c) in enumerate(series):
            xs = [i + (k - 1) * 0.27 for i in range(3)]
            ax.bar(xs, vals, width=0.25, color=c, edgecolor="white", label=name)
            for xx, v in zip(xs, vals):
                ax.text(xx, v, f"{v:g}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(3), depth)
        ax.set_xlabel("Tokens already in the context")
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=8)
    # report, Table 5: the baseline's 44 failed turns repeated with the reference history
    ax = axes[2]
    style(ax)
    causes = [("History does not fit in 16k", 23), ("Passes: knock-on of an earlier failure", 9),
              ("Fails again: wrong model decision", 8), ("Overflows inside the turn", 4)]
    for i, (name, v) in enumerate(causes):
        ax.barh(i, v, height=0.6, color=BLUE, edgecolor="white")
        ax.text(v + 0.5, i, str(v), va="center", fontsize=8)
    ax.set_yticks(range(4), [c[0] for c in causes], color=INK, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 27)
    ax.set_title("Why the baseline's 44 failed turns fail", fontsize=9)
    fig.tight_layout()
    save(fig, "readme_baseline.png")


def main():
    rows = list(csv.DictReader(open(OUT / "pareto_points.csv", encoding="utf-8")))
    steps_wall_and_energy(rows)
    time_split()
    accuracy()
    flash_attention()
    threads()
    decode_by_depth()
    full_split()
    memory()
    baseline()


if __name__ == "__main__":
    main()
