"""Self-test: replay every task's answer key through harness.run.run_session with a fake server.

  python -m harness.selftest            # all dev + test tasks (BFCL and custom)
  python -m harness.selftest ID,ID      # selected tasks
  python -m harness.selftest --compact  # same, with S5a+S5b compaction on (must not change scoring)
  python -m harness.selftest --compact --harness  # also H1/H2/H3 output filters (must not change scoring)

A perfect agent must score session success, per-turn accuracy and call validity of 1.0 on every task.
Run it after any change to the harness, tasks, or checks. No model or server needed."""
import io
import json
import sys
import types

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import bfcl, run                       # noqa: E402

_SCHEMAS = bfcl.load_schemas()
def parse_call(call):
    return bfcl.parse_call(call, _SCHEMAS)

bfcl.use_bfcl()
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI   # noqa: E402


class FakeServer:
    def __init__(self, task):
        self.replies = []
        for calls in task["ground_truth"]:
            block = "\n".join("<tool_call>\n" + json.dumps({"name": n, "arguments": a}) + "\n</tool_call>"
                              for n, a in map(parse_call, calls))
            self.replies += [block, "Done."]
    def render(self, messages, tools, kw): return json.dumps(messages)
    def complete(self, prompt, **kw):
        return {"content": self.replies.pop(0), "tokens_evaluated": len(prompt) // 4, "timings": {}}
    def reset_peak_rss(self): pass
    def peak_rss_kb(self): return None


args = [a for a in sys.argv[1:] if a not in ("--compact", "--harness")]
HARNESS = "--harness" in sys.argv[1:]   # H1+H2+H3 output filters on as well
COMPACT = "--compact" in sys.argv[1:]
cfg = types.SimpleNamespace(max_steps=20, n_predict=512, temperature=0.0, seed=1, cache_prompt=False, append_prompt=False,
                            compact_outputs=COMPACT, compact_lists=32 if COMPACT else None,
                            dedup_calls=HARNESS, dedup_text=HARNESS, cap_strings=160 if HARNESS else None)
raw = bfcl.load_schemas()
schemas = {s["name"]: s for s in raw}
tools = bfcl.to_openai_tools(raw)
ids = args[0].split(",") if args else [t["id"] for s in ("dev", "test") for t in bfcl.load_tasks(s)]
bad = 0
for task in bfcl.load_tasks(",".join(ids)):
    s = run.run_session(task, FakeServer(task), cfg, tools, schemas, GORILLA_TO_OPENAPI, io.StringIO(), "t1", None)
    ok = s["session_success"] and s["per_turn_accuracy"] == 1.0 and s["call_validity"] == 1.0
    bad += not ok
    print(f"{task['id']:28} success={s['session_success']} per_turn={s['per_turn_accuracy']} validity={s['call_validity']} "
          f"bfcl={s['bfcl_checker_success']} check={s['functional_check']} {'' if ok else '<-- PROBLEM ' + str(s['official_error_type'])}")
print("ALL OK" if not bad else f"{bad} PROBLEMS")
sys.exit(1 if bad else 0)
