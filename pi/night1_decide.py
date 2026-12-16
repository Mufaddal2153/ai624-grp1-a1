#!/usr/bin/env python3
"""Night 1 decisions, fixed before the runs (2026-12-16). Prints one word on stdout; reasons go to stderr.

  threads  <S2a run> <S4 run>   -> 3 or 4
  fa       <S4 run>  <S4b run>  -> off or on

Speeds are session aggregates over the 5 Pi tasks: prefill t/s = prompt tokens processed / prefill time,
decode t/s = generated tokens / decode time (per-token rates, so a changed route does not decide the result).

threads: keep 3 (S4) unless its prefill or decode t/s is more than 5% below S2a's (4 threads); then 4.
fa:      keep flash attention off (S4b) if its decode t/s is higher than S4's, its prefill t/s is not more than
         5% lower, and its correct turns are not fewer; otherwise on.
A run that throttled (get_throttled != 0x0) or has fewer than 5 sessions loses: the previous setting stays.
"""
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "results" / "runs"
TOL = 0.05


def stats(d):
    p = RUNS / d / "sessions.jsonl"
    rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    pre = sum(r["prefill_ms"] for r in rs) / 1e3
    dec = sum(r["decode_ms"] for r in rs) / 1e3
    thr = {(r.get("energy") or {}).get("throttled_bits") for r in rs} | {r.get("throttled") for r in rs}
    return dict(n=len(rs), pp=sum(r["prompt_processed"] for r in rs) / pre if pre else 0,
                tg=sum(r["generated"] for r in rs) / dec if dec else 0,
                ok=sum(sum(map(bool, r["per_turn_correct"])) for r in rs),
                throttled=bool(thr - {None, "0x0"}))


def main():
    what, a, b = sys.argv[1:4]
    A, B = stats(a), stats(b)
    print(f"{what}: {a} {A}\n{what}: {b} {B}", file=sys.stderr)
    bad = B["n"] < 5 or B["throttled"]
    if what == "threads":
        ok = not bad and B["pp"] >= (1 - TOL) * A["pp"] and B["tg"] >= (1 - TOL) * A["tg"]
        print("3" if ok else "4")
    elif what == "fa":
        ok = not bad and B["tg"] > A["tg"] and B["pp"] >= (1 - TOL) * A["pp"] and B["ok"] >= A["ok"]
        print("off" if ok else "on")
    else:
        sys.exit(f"unknown decision {what}")


if __name__ == "__main__":
    main()
