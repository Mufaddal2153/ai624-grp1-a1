#!/usr/bin/env python3
"""S5b design check (dev only, no model): does a list cap hide anything the correct solution needs?

Replays each task's answer key on BFCL's backends. For every tool output, the values the cap removed are
"hidden" = scalar leaves of the raw output that no longer appear in the shown output. A *miss* is a value used
by a later answer-key call (same turn or later) that was hidden by an earlier output and never visible anywhere
else (another shown output or the user's messages). Strings inside message arguments are split into words, so a
detail the agent must copy into a message counts too.

  py -3 -m analysis.cap_check --split dev --caps 16,32,64
"""
import argparse
import json
import re

from harness import bfcl
from harness.compact import _parse, compact


def leaves(v, acc):
    if isinstance(v, dict):
        for x in v.values():
            leaves(x, acc)
    elif isinstance(v, (list, tuple)):
        for x in v:
            leaves(x, acc)
    elif v is not None and v is not Ellipsis:
        acc.add(str(v))
    return acc


def atoms(args):
    out = set()
    for v in leaves(args, set()):
        out.add(v)
        out.update(w for w in re.findall(r"[A-Za-z0-9_.]+", v) if len(w) > 1)
    return out


def user_text(turn_msgs):
    return " ".join(m.get("content", "") for m in turn_msgs if m.get("role") == "user")


def check_task(task, cap):
    backend = bfcl.Backend(task, f"capcheck_{cap}_{task['id']}")
    hidden, visible_text, misses, n_capped = {}, "", [], 0
    for k, calls in enumerate(task["ground_truth"]):
        visible_text += " " + user_text(task["question"][k])
        for call in calls:
            name, args = bfcl.parse_call(call)
            need = {a for a in atoms(args) if a in hidden and a not in visible_text}
            misses += [{"turn": k, "call": call, "value": a, "hidden_by": hidden[a]} for a in sorted(need)]
            out = backend.run([call])[0]
            shown = compact(out, cap)
            visible_text += " " + shown
            if shown != out:
                raw_obj, shown_obj = _parse(out), _parse(shown)
                if raw_obj is not None:
                    gone = leaves(raw_obj, set()) - (leaves(shown_obj, set()) if shown_obj is not None else set())
                    n_capped += 1
                    for g in gone:
                        hidden.setdefault(g, f"turn {k} {name}")
    return misses, n_capped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--caps", default="16,32,64")
    cfg = ap.parse_args()
    if "test" in cfg.split:
        raise SystemExit("design check: dev only")
    bfcl.use_bfcl()
    tasks = bfcl.load_tasks(cfg.split)
    for cap in [int(c) for c in cfg.caps.split(",")]:
        total, capped, per_task = 0, 0, {}
        for t in tasks:
            m, n = check_task(t, cap)
            capped += n
            if m:
                per_task[t["id"]] = m
                total += len(m)
        print(f"cap {cap}: {capped} outputs changed, {total} misses in {len(per_task)} tasks")
        for tid, ms in per_task.items():
            for m in ms:
                print(f"   {tid} turn {m['turn']}: {m['call']}  needs {m['value']!r} (hidden by {m['hidden_by']})")


if __name__ == "__main__":
    main()
