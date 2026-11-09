#!/usr/bin/env python3
"""Build the frozen BFCL tool list and dev/test split (TradingBot + MessageAPI).

Usage: python tasks/build_bfcl_subset.py [--bfcl external/gorilla/berkeley-function-call-leaderboard]

Writes tasks/bfcl_split.json and tasks/tool_schemas.json. The split depends only on SEED and the
BFCL data files, so rerunning it reproduces the same result. Do not change SEED or the test sizes
after the baseline has started.
"""
import argparse
import collections
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

SEED = 624
BACKENDS = {"TradingBot": "trading_bot.json", "MessageAPI": "message_api.json"}
# Test tasks per stratum: 1/3 of each group, so both task types keep their proportions.
TEST_COUNTS = {("TradingBot",): 7, ("MessageAPI", "TradingBot"): 4}
TASK_FILE = "BFCL_v4_multi_turn_long_context.json"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def task_number(task_id):
    return int(task_id.rsplit("_", 1)[1])


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--bfcl", type=Path, default=root / "external/gorilla/berkeley-function-call-leaderboard")
    args = ap.parse_args()
    data = args.bfcl / "bfcl_eval/data"

    schemas, tool_backend = [], {}
    for backend, filename in BACKENDS.items():
        for schema in read_jsonl(data / "multi_turn_func_doc" / filename):
            if schema["name"] in tool_backend:
                raise SystemExit(f"duplicate tool name across backends: {schema['name']}")
            tool_backend[schema["name"]] = backend
            schemas.append({"backend": backend, **schema})

    answers = {a["id"]: a["ground_truth"] for a in read_jsonl(data / "possible_answer" / TASK_FILE)}
    tasks = [t for t in read_jsonl(data / TASK_FILE)
             if "TradingBot" in t["involved_classes"] and set(t["involved_classes"]) <= set(BACKENDS)]

    for task in tasks:
        calls = [c for turn in answers[task["id"]] for c in turn]
        names = {re.match(r"\s*([\w.]+)\(", c).group(1).split(".")[-1] for c in calls}
        if names - set(tool_backend):
            raise SystemExit(f"{task['id']} needs tools outside the subset: {sorted(names - set(tool_backend))}")

    strata = collections.defaultdict(list)
    for task in tasks:
        strata[tuple(sorted(task["involved_classes"]))].append(task["id"])
    if set(strata) != set(TEST_COUNTS):
        raise SystemExit(f"unexpected task groups: {sorted(strata)}")

    rng = random.Random(SEED)
    test, dev = [], []
    for stratum in sorted(strata):
        ids = sorted(strata[stratum], key=task_number)
        chosen = set(rng.sample(ids, TEST_COUNTS[stratum]))
        test += [i for i in ids if i in chosen]
        dev += [i for i in ids if i not in chosen]
    test.sort(key=task_number)
    dev.sort(key=task_number)

    by_id = {t["id"]: t for t in tasks}
    def describe(ids):
        return {"tasks": len(ids), "turns": sum(len(by_id[i]["question"]) for i in ids),
                "ground_truth_calls": sum(len(turn) for i in ids for turn in answers[i]),
                "with_message_api": sum("MessageAPI" in by_id[i]["involved_classes"] for i in ids)}

    commit = subprocess.run(["git", "-C", str(args.bfcl), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    source_sha = hashlib.sha256((data / TASK_FILE).read_bytes()).hexdigest()
    result = {
        "bfcl_commit": commit, "source_file": TASK_FILE, "source_sha256": source_sha, "seed": SEED,
        "backends": list(BACKENDS), "n_tools": len(schemas),
        "tasks_with_excluded_functions": sorted((i for i in by_id if by_id[i].get("excluded_function")), key=task_number),
        "summary": {"dev": describe(dev), "test": describe(test)},
        "dev": dev, "test": test,
    }
    out = root / "tasks"
    (out / "bfcl_split.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "tool_schemas.json").write_text(json.dumps(schemas, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("dev",)}, indent=2))


if __name__ == "__main__":
    main()
