#!/usr/bin/env python3
"""Per-turn accuracy vs session success: where does the gap come from?

  python analysis/gap.py --free results/runs/baseline-bf16-host_20261122_012100 \
                         [--oracle results/runs/oracle-bf16-host_<ts>]

Free run (the baseline as deployed): each graded turn is classified as
  correct            the turn passed the state + response checks
  first_error        failed, and every earlier graded turn had passed (clean history)
  after_error        failed after an earlier graded turn had already failed (possible cascade)
  overflow           the session hit the context limit during this turn
  unreached          the session had already ended (overflow) before this turn
Oracle run (harness/oracle.py): each turn starts from the answer key's history, so no cascade and, at 64k context,
no overflow. Its accuracy is the model's per-turn ability on its own; `fits_16k` says whether that turn could
even be attempted inside the baseline's 16k context. Comparing the two attributes the gap to its causes.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def free_breakdown(run_dir):
    rows = []
    for s in jsonl(Path(run_dir) / "sessions.jsonl"):
        seen_error = False
        overflow_turn = s["turns_reached"] - 1 if s["error"] == "context_overflow" else None
        for k, c in enumerate(s["per_turn_correct"]):
            if c is None:
                continue                     # irrelevance turns are not graded
            if overflow_turn is not None and k > overflow_turn:
                cls = "unreached"
            elif c:
                cls = "correct"              # includes turns whose calls were right but overflowed while answering
            elif k == overflow_turn:
                cls = "overflow"
            else:
                cls = "after_error" if seen_error else "first_error"
            if cls in ("first_error", "after_error", "overflow"):
                seen_error = True
            rows.append({"task": s["task"], "turn": k, "custom": s.get("custom", s["task"].startswith("custom")), "cls": cls, "correct": bool(c)})
    return rows


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--free", required=True)
    ap.add_argument("--oracle")
    a = ap.parse_args()

    free = free_breakdown(a.free)
    sessions = jsonl(Path(a.free) / "sessions.jsonl")
    print(f"== Free run (baseline): {len(sessions)} sessions, success {sum(s['session_success'] for s in sessions)}")
    for group, keep in [("BFCL", lambda r: not r["custom"]), ("custom", lambda r: r["custom"]), ("all", lambda r: True)]:
        rs = [r for r in free if keep(r)]
        c = Counter(r["cls"] for r in rs)
        reached = [r for r in rs if r["cls"] not in ("unreached",)]
        print(f"  {group:6} graded turns {len(rs):3} | " + " ".join(f"{k}={c[k]}" for k in
              ("correct", "first_error", "after_error", "overflow", "unreached"))
              + f" | per-turn acc {pct(c['correct'], len(rs))}, over reached turns {pct(c['correct'], len(reached))}"
              + f", on clean history {pct(c['correct'], c['correct'] + c['first_error'])}")

    if not a.oracle:
        return
    orc = [r for r in jsonl(Path(a.oracle) / "oracle_turns.jsonl") if r["graded"]]
    ctx = json.loads((Path(a.oracle) / "oracle_run.json").read_text(encoding="utf-8"))["args"]["ctx"]
    by_key = {(r["task"], r["turn"]): r for r in orc}
    out = lambda r: "too_long" if r["error"] == "prefix_too_long" else ("pass" if r["correct"] else "fail")
    print(f"\n== Oracle prefix (correct history, context {ctx}): {len(orc)} graded turns")
    for group, keep in [("BFCL", lambda r: not r["custom"]), ("custom", lambda r: r["custom"]), ("all", lambda r: True)]:
        rs = [r for r in orc if keep(r)]
        c = Counter(map(out, rs))
        att = c["pass"] + c["fail"]
        print(f"  {group:6} correct history does not fit: {c['too_long']:2} | attempted {att:2}: "
              f"pass {pct(c['pass'], att)} | overflowed mid-turn {sum(r['error'] == 'context_overflow' for r in rs)}")

    agree = [(bool(by_key[(r["task"], 0)]["correct"]), r["correct"]) for r in free
             if r["turn"] == 0 and (r["task"], 0) in by_key]
    print(f"  turn-0 consistency (identical prompt to the free run): {sum(x == y for x, y in agree)}/{len(agree)} agree")

    print("\n== Same turn, two conditions: free-run class -> oracle outcome")
    tab = defaultdict(Counter)
    for r in free:
        o = by_key.get((r["task"], r["turn"]))
        if o is not None:
            tab[r["cls"]][out(o)] += 1
    for cls in ("correct", "first_error", "after_error", "overflow", "unreached"):
        t = tab[cls]
        print(f"  {cls:12} n={sum(t.values()):3}  oracle pass {t['pass']:3}  fail {t['fail']:3}  history too long {t['too_long']:3}")

    print("\n== Sessions: observed vs every turn passing with correct history")
    per_task = defaultdict(list)
    for r in orc:
        per_task[r["task"]].append(out(r))
    for s in sessions:
        o = per_task.get(s["task"], [])
        print(f"  {s['task']:28} observed={s['session_success']!s:5}  oracle " + " ".join(o)
              + f"  -> {'all pass' if o and all(x == 'pass' for x in o) else ''}")
    n_all = sum(1 for v in per_task.values() if v and all(x == "pass" for x in v))
    n_fit = sum(1 for v in per_task.values() if v and "too_long" not in v)
    print(f"  tasks whose every turn fits at this context with correct history: {n_fit}/{len(per_task)}; "
          f"tasks whose every turn passes in isolation: {n_all}")


if __name__ == "__main__":
    main()
