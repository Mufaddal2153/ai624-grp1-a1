#!/usr/bin/env python3
"""Generate the tables and figures of the report from the run logs.

    python report/make_assets.py          # needs matplotlib; no model or Pi

Writes report/tables/*.tex (the summary and appendix tables) and report/figures/*.pdf (the three data figures). Every number comes from
results/runs/*/{sessions,steps}.jsonl, results/runs/*/run_*.json and results/bench/kv-*/bench_*.jsonl.
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "results" / "runs"
BENCH = HERE.parent / "results" / "bench"
TABLES, FIGURES = HERE / "tables", HERE / "figures"

PI5 = [f"multi_turn_long_context_{n}" for n in (101, 111, 113, 120, 130)]
FINAL_RUN, BASE_HOST = "final-h10-full-test_n4", "baseline-bf16-host_20261122_012100"

# id, change, category, status, Pi runs, host run
STEPS = [
    ("S0", "Baseline: BF16, stateless client", "--", "baseline",
     ["baseline-bf16_20261123_212743", "baseline-bf16-t130_20261127_003535"], BASE_HOST),
    ("S1", "F16 weights", "Weight format", "accepted", ["f16_p2"], "f16-host_20261205_133749"),
    ("S2", "Prompt-prefix caching", "Runtime", "accepted", ["f16-cache_p2"], "f16-cache-host_p2"),
    ("S3", "Q8_0 weights", "Weight quant.", "accepted", ["q8-cache_p2"], "q8-0-host_p2"),
    ("S2a", "Append-only prompts", "Runtime", "accepted", ["q8-cache-append_p2"], "q8-cache-append-host_p2"),
    ("S4", "Three threads", "Runtime", "accepted", ["s4-t3_n1"], "q8-cache-append-host_p2"),
    ("S4b", "Flash attention disabled", "Runtime", "accepted", ["s4b-fa0_n1"], "q8-cache-append-host_p2"),
    ("S5a", "Numeric-list summarization", "Context", "accepted", ["s5a_n1"], "s5a-compact-test-host_20261216_145518"),
    ("S5b", "List truncation (32 items)", "Context", "accepted", ["s5b32_n1"], "s5b32-gpu-test-host_20261216_211102"),
    ("S8", "Q8_0 key cache", "KV quant.", "accepted", ["s8-ctkq8_n2"], "s5b32-gpu-test-host_20261216_211102"),
    ("S7", "Q4_K_M weights", "Weight quant.", "rejected", ["s7-q4km-plain_n2"],
     "s7-q4km-plain-test-host_20261217_070319"),
    ("S10", "Answer cap (48 tokens)", "Harness", "accepted", ["s10-cap48_n2"], "s10-cap48-test-host_20261217_091921"),
    ("S11", "Prompt-lookup speculation", "Speculation", "accepted", ["s11-ngram_n2"],
     "s11-ngram-test-host_20261217_093356"),
    ("H3", "Text truncation (160 chars)", "Context", "accepted", ["h3-cap160_n3"], "h3-test-host_20261217_151236"),
    ("H1", "Text deduplication", "Context", "accepted", ["h13-cap160-dedup_n3"], "h13-test-host_20261217_155407"),
    ("H6", "System-prompt KV snapshot", "Runtime", "accepted", ["h6-snapshot_n4"], "h6-test-host_20261219_210451"),
    ("H10", "Late-call completion", "Harness", "accepted", ["h10-anywhere_n4"], "h10-test-host_20261220_005702"),
]
HOST_ONLY = [
    ("S7", "Q4_K_M, imatrix from WikiText-2", "Weight quant.", "s7-q4km-imat-generic-test-host_20261217_085136"),
    ("S7", "Q4_K_M, imatrix from own traces", "Weight quant.", "s7-q4km-imat-own-test-host_20261217_080431"),
    ("S9", "LoRA distillation, 2 epochs", "Distillation", "s9-lora-r16-test-host_20261217_053430"),
    ("S9b", "LoRA distillation, 1 epoch", "Distillation", "s9b-lora-r16-e1-test-host_20261217_080435"),
]
FULL_SPLIT = [("Through S8", "s8-full-test_n2"), ("Through S11", "final-s11-full-test_n2"),
              ("Through H1", "final-h13-full-test_n3"), ("Final", FINAL_RUN)]


# ---------------------------------------------------------------- data

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sessions(run, tasks=None):
    rows = jsonl(RUNS / run / "sessions.jsonl")
    return [r for r in rows if tasks is None or r["task"] in tasks]


def summary(rows):
    """Totals over sessions. Energy, memory and temperature exist only for Pi runs."""
    total = lambda key: sum(r[key] for r in rows)
    s = dict(ok=sum(bool(p) for r in rows for p in r["per_turn_correct"]), turns=total("turns"),
             passed=sum(bool(r["session_success"]) for r in rows), sessions=len(rows),
             valid=total("valid_calls"), calls=total("calls"),
             overflows=sum(r["error"] == "context_overflow" for r in rows), steps=total("steps"),
             wall=total("wall_s"), prefill=total("prefill_ms") / 1e3, decode=total("decode_ms") / 1e3,
             tool_ms=total("tool_ms"), processed=total("prompt_processed"), generated=total("generated"))
    if all(r.get("energy") for r in rows):
        s.update(kj=sum(r["energy"]["energy_j"] for r in rows) / 1e3, rss=max(r["peak_rss_kb"] for r in rows) / 2**20,
                 temp=max(r["energy"]["temp_max_c"] for r in rows))
    return s


def pi5(runs):
    """Pi-5 summary of one configuration, plus median step latency and startup times of the first server launch."""
    rows = [r for run in runs for r in sessions(run, PI5)]
    assert sorted(r["task"] for r in rows) == PI5, runs
    s = summary(rows)
    s["median_step"] = statistics.median(
        t["latency_ms"] / 1e3 for run in runs for t in jsonl(RUNS / run / "steps.jsonl")
        if t["task"] in PI5 and any(r["task"] == t["task"] and r["attempt"] == t["attempt"] for r in rows))
    first = next(r for r in rows if r["cold_time_to_first_call_s"] is not None)
    s["cold"], s["warm_first"] = first["cold_time_to_first_call_s"], first["warm_time_to_first_call_s"]
    s["warm_later"] = statistics.mean(r["warm_time_to_first_call_s"] for r in rows
                                      if r["cold_time_to_first_call_s"] is None)
    s["ready"] = json.loads((RUNS / runs[0] / f"run_{first['attempt']}.json").read_text(encoding="utf-8"))["server_ready_s"]
    return s


# ---------------------------------------------------------------- tables

def tex(text):
    return text.replace("_", r"\_")


def n(value, digits=0):
    return f"{value:,.{digits}f}"


def write_table(name, spec, header, blocks):
    """blocks: lists of rows, separated by a rule."""
    body = "\n\\midrule\n".join("\n".join(" & ".join(row) + r" \\" for row in block) for block in blocks)
    (TABLES / f"{name}.tex").write_text(
        f"% Generated by report/make_assets.py. Do not edit.\n\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n"
        f"{header}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8", newline="\n")


def head(*cells):
    """Header cells; a cell with a line break becomes a stacked cell."""
    out = []
    for c in cells:
        align = "l" if c.startswith("<") else "r"
        c = c.lstrip("<")
        out.append(rf"\shortstack[{align}]{{{c}}}" if r"\\" in c else c)
    return " & ".join(out) + r" \\"


def outcome(s):
    return [f"{s['passed']}/{s['sessions']}", f"{s['valid']}/{s['calls']}", str(s["overflows"])]


def make_tables(pi, final):
    rows = []
    for name, run in FULL_SPLIT:
        s = summary(sessions(run))
        rows.append([name, f"{s['ok']}/{s['turns']}", *outcome(s), str(s["steps"]), n(s["wall"]), n(s["prefill"]),
                     n(s["decode"]), n(s["kj"], 1), n(s["rss"], 2), n(s["temp"], 1)])
    write_table("fullsplit", "lrrrrrrrrrrr",
                head("Stack", "Turns", "Sessions", r"Valid\\calls", r"Over-\\flows", "Steps", r"Wall\\(s)",
                     r"Prefill\\(s)", r"Decode\\(s)", r"Energy\\(kJ)", r"Peak RSS\\(GiB)", r"Max\\\textdegree C"),
                [rows])

    base = {r["task"]: r for r in sessions(BASE_HOST)}
    last = sorted(sessions(FINAL_RUN), key=lambda r: (r["custom"], r["task"]))
    correct = lambda r: f"{sum(map(bool, r['per_turn_correct']))}/{r['turns']}"
    rows = []
    for r in last:
        b = base[r["task"]]
        rows.append([("custom " if r["custom"] else "") + r["task"].rsplit("_", 1)[1],
                     correct(b) + (r"\rlap{*}" if b["error"] == "context_overflow" else ""), correct(r),
                     "pass" if r["session_success"] else "fail", str(r["steps"]), n(r["final_context_tokens"]),
                     n(r["wall_s"]), n(r["energy"]["energy_j"])])
    b, s = summary(list(base.values())), summary(last)
    total = ["Total", f"{b['ok']}/{b['turns']}", f"{s['ok']}/{s['turns']}", f"{s['passed']}/{s['sessions']}",
             str(s["steps"]), "", n(s["wall"]), n(s["kj"] * 1e3)]
    write_table("tasks", "lrrrrrrr",
                head("Task", r"Baseline\\turns", r"Final\\turns", r"Final\\session", "Steps", r"Largest\\context",
                     "Wall (s)", "Energy (J)"), [rows, [total]])

    def host_cells(run):
        s = summary(sessions(run))
        return [f"{s['ok']}/{s['turns']}", n(100 * s["ok"] / s["turns"], 1), *outcome(s)]
    rows = [[sid, tex(change), cat, status, *host_cells(host), f"{pi[sid]['ok']}/{pi[sid]['turns']}", *outcome(pi[sid])]
            for sid, change, cat, status, _, host in STEPS]
    only = [[sid, tex(change), cat, "rejected", *host_cells(host), "--", "--", "--", "--"]
            for sid, change, cat, host in HOST_ONLY]
    write_table("effectiveness", "llllrrrrrrrrr",
                r" & & & & \multicolumn{5}{c}{Test-15, host (71 turns)} & \multicolumn{4}{c}{Pi-5, Raspberry Pi (17 turns)} \\"
                "\n" r"\cmidrule(lr){5-9}\cmidrule(l){10-13}" "\n"
                + head("Step", "Configuration change", "Category", "Status", "Turns", r"\%", "Sessions", "Valid calls",
                       "Overflows", "Turns", "Sessions", "Valid calls", "Overflows"), [rows, only])

    base_wall = pi["S0"]["wall"]

    def cost(s):
        return [n(s["wall"]), n(base_wall / s["wall"], 1) + r"\x", n(s["kj"], 1), n(s["rss"], 2)]

    def scores(run):
        s = summary(sessions(run))
        return [f"{s['ok']}/{s['turns']}", f"{s['passed']}/{s['sessions']}"]
    rows = [[sid, tex(change), status, *cost(pi[sid]), *scores(host)] for sid, change, _, status, _, host in STEPS]
    only = [[sid, tex(change), "rejected", "--", "--", "--", "--", *scores(host)] for sid, change, _, host in HOST_ONLY]
    last = [["Final", "H10 configuration, full-split run", "final", *cost(final), *scores(FINAL_RUN)]]
    write_table("summary", "lllrrrrrr",
                r" & & & \multicolumn{4}{c}{Pi-5, Raspberry Pi} & \multicolumn{2}{c}{Test-15} \\" "\n"
                r"\cmidrule(lr){4-7}\cmidrule(l){8-9}" "\n"
                + head("Step", "Configuration change", "Status", r"Wall\\(s)", r"Speedup\\vs.\ S0", r"Energy\\(kJ)",
                       r"Peak RSS\\(GiB)", "Turns", "Sessions"), [rows, last, only])

    mark = {sid: r"\rlap{$^\ddagger$}" for sid, _, _, status, _, _ in STEPS if status == "rejected"}

    def latency(name, s):
        return [name, str(s["steps"]), n(s["wall"]), n(pi["S0"]["wall"] / s["wall"], 1) + r"\x", n(s["prefill"]),
                n(s["decode"]), n(s["tool_ms"]), n(s["median_step"], 0 if s["median_step"] >= 1000 else 1),
                n(s["processed"]), n(s["generated"]), n(s["processed"] / s["prefill"], 1),
                n(s["generated"] / s["decode"], 2)]
    write_table("latency", "lrrrrrrrrrrr",
                r" & & \multicolumn{6}{c}{Latency} & \multicolumn{2}{c}{Tokens} & \multicolumn{2}{c}{Tokens/s} \\" "\n"
                r"\cmidrule(lr){3-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}" "\n"
                + head("Step", "Steps", r"Wall\\(s)", r"Speedup\\vs.\ S0", r"Prefill\\(s)", r"Decode\\(s)", r"Tool\\(ms)",
                       r"Median\\step (s)", r"Prompt\\processed", r"Gener-\\ated", "Prefill", "Decode"),
                [[latency(sid + mark.get(sid, ""), pi[sid]) for sid in pi], [latency("Final", final)]])

    def resources(name, s):
        t = lambda v: n(v, 0 if v >= 1000 else 1)
        return [name, n(s["kj"], 1), n(s["kj"] * 1e3 / s["wall"], 2), n(s["kj"] / s["ok"], 2), n(s["rss"], 2),
                n(s["temp"], 1), t(s["ready"]), t(s["cold"]), t(s["warm_first"]), t(s["warm_later"])]
    write_table("resources", "lrrrrrrrrr",
                r" & \multicolumn{3}{c}{Energy} & & & \multicolumn{4}{c}{Time to first call (s)} \\" "\n"
                r"\cmidrule(lr){2-4}\cmidrule(l){7-10}" "\n"
                + head("Step", r"Energy\\(kJ)", r"Power\\(W)", r"kJ/correct\\turn", r"Peak RSS\\(GiB)",
                       r"Max\\\textdegree C", r"Server\\ready", r"Process-\\cold", r"Warm,\\first task",
                       r"Warm,\\later tasks"),
                [[resources(sid + mark.get(sid, ""), pi[sid]) for sid in pi], [resources("Final", final)]])


# ---------------------------------------------------------------- figures

BLUE, ORANGE, DARK, TEXT, MUTED, GRID = "#257de0", "#f47230", "#5c5c5c", "#191919", "#666666", "#e2e2e2"


def style(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, length=0)


def make_figures(pi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    commas = FuncFormatter(lambda v, _: f"{v:,.0f}")
    save = lambda fig, name: (fig.savefig(FIGURES / name, bbox_inches="tight", pad_inches=0.03,
                                          metadata={"CreationDate": None}), plt.close(fig))

    # Figure 2: accuracy against wall time and energy
    acc = {sid: 100 * (h := summary(sessions(host)))["ok"] / h["turns"] for sid, _, _, _, _, host in STEPS}
    status = {sid: st for sid, _, _, st, _, _ in STEPS}
    path = [sid for sid in pi if status[sid] != "rejected"]
    labels = {"S0": (0, 7), "S1": (0, 7), "S2": (1, -12), "S4b": (-4, 7), "S5a": (12, -1), "S7": (0, 7),
              "S5b": (6, 8), "S11": (-3, -12), "H10": (0, 7), "H1": (0, 7)}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.85), sharey=True)
    for ax, key, xlabel, ticks in ((axes[0], "wall", "Wall time, s (log scale)", (500, 2000, 10000, 50000)),
                                   (axes[1], "kj", "Energy, kJ (log scale)", (5, 20, 100, 400))):
        style(ax)
        ax.set_xscale("log")
        x = {sid: pi[sid][key] for sid in pi}
        ax.plot([x[s] for s in path], [acc[s] for s in path], color="#9c9c9c", linewidth=1.1, zorder=1)
        ax.plot([x["S8"], x["S7"]], [acc["S8"], acc["S7"]], color="#9c9c9c", linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
        for st, color, marker, name in (("accepted", BLUE, "o", "Accepted"), ("baseline", TEXT, "s", "Baseline"),
                                        ("rejected", ORANGE, "D", "Rejected")):
            ids = [s for s in pi if status[s] == st]
            ax.scatter([x[s] for s in ids], [acc[s] for s in ids], s=26, color=color, marker=marker,
                       edgecolors="white", linewidths=0.7, zorder=3, label=name)
        for sid, offset in labels.items():
            ax.annotate(sid, (x[sid], acc[sid]), xytext=offset, textcoords="offset points", ha="center", va="center",
                        fontsize=7, color=TEXT)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(commas)
        ax.set_xlim(min(x.values()) / 1.6, max(x.values()) * 1.8)
        ax.set_ylim(30, 72)
        ax.set_xlabel(xlabel, color=MUTED)
    axes[0].set_ylabel("Turn accuracy, Test-15 (%)", color=MUTED)
    axes[1].legend(loc="upper right", frameon=False, fontsize=7, labelcolor=TEXT, borderaxespad=0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "pareto.pdf")

    # Figure 3: prefill and decode time of the accepted steps
    rows = [(sid, change) for sid, change, _, st, _, _ in STEPS if st == "accepted"]
    fig, ax = plt.subplots(figsize=(6.4, 3.35))
    style(ax, "x")
    y = range(len(rows))
    prefill, decode = [pi[s]["prefill"] for s, _ in rows], [pi[s]["decode"] for s, _ in rows]
    ax.barh(y, prefill, height=0.6, color=BLUE, edgecolor="white", linewidth=0.8, label="Prefill")
    ax.barh(y, decode, left=prefill, height=0.6, color=ORANGE, edgecolor="white", linewidth=0.8, label="Decode")
    for i, (sid, _) in enumerate(rows):
        ax.text(prefill[i] + decode[i] + 45, i, f"{pi[sid]['wall']:,.0f} s", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(list(y), [f"{sid}  {change}" for sid, change in rows], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 4600)
    ax.xaxis.set_major_locator(FixedLocator(range(0, 4001, 1000)))
    ax.xaxis.set_major_formatter(commas)
    ax.set_xlabel("Time on the Pi-5 task set (s)", color=MUTED)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=TEXT)
    save(fig, "time_split.pdf")

    # Figure 4: flash attention and cache format
    series = [("kv-fa0-f16_20261216_142624", "FA off, F16 K/V", BLUE, "o", "-"),
              ("kv-fa1-f16_20261216_145044", "FA on, F16 K/V", ORANGE, "s", "-"),
              ("kv-fa1-q8q8_20261216_151634", "FA on, Q8_0 K/V", DARK, "D", "--")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2))
    for ax, field, title in ((axes[0], "n_prompt", "Prefill, tokens/s"), (axes[1], "n_gen", "Decode, tokens/s")):
        style(ax, "y")
        for run, label, color, marker, line in series:
            points = sorted((r["n_depth"], r["avg_ts"]) for f in (BENCH / run).glob("bench_*.jsonl")
                            for r in jsonl(f) if r[field])
            ax.plot([d / 1024 for d, _ in points], [v for _, v in points], color=color, marker=marker, linestyle=line,
                    linewidth=1.6, markersize=5, markeredgecolor="white", markeredgewidth=0.7, label=label)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, 8, 15])
        ax.set_title(title, loc="left", fontsize=8, color=TEXT)
        ax.set_xlabel("Context depth (thousands of tokens)", color=MUTED)
    fig.tight_layout(w_pad=1.0)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=7.5)
    save(fig, "attention.pdf")


def main():
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    pi = {sid: pi5(runs) for sid, _, _, _, runs, _ in STEPS}
    make_tables(pi, pi5([FINAL_RUN]))
    make_figures(pi)
    print("wrote", *sorted(p.relative_to(HERE).as_posix() for d in (TABLES, FIGURES) for p in d.iterdir()))


if __name__ == "__main__":
    main()
