"""BFCL glue: load our frozen tasks and tool schemas, execute calls on BFCL's own backend classes,
and score sessions with BFCL's own checker, so scoring matches the official benchmark."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BFCL = ROOT / "external/gorilla/berkeley-function-call-leaderboard"
TASK_FILE = "BFCL_v4_multi_turn_long_context.json"
TEST_CATEGORY = "multi_turn_long_context"   # makes BFCL load the backends with long_context=True


def use_bfcl(path=None):
    """Put BFCL's package on the import path (it only needs the standard library)."""
    p = str(Path(path) if path else DEFAULT_BFCL)
    if p not in sys.path:
        sys.path.insert(0, p)
    return Path(p)


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_tasks(split, bfcl_path=None, split_file=None, custom_file=None):
    """split: 'dev' / 'test' (BFCL tasks of that split, then our custom tasks of that split),
    'bfcl-dev' / 'bfcl-test' / 'custom-dev' / 'custom-test', or a comma-separated list of task ids."""
    data = use_bfcl(bfcl_path) / "bfcl_eval/data"
    frozen = json.loads(Path(split_file or ROOT / "tasks/bfcl_split.json").read_text(encoding="utf-8"))
    custom_path = Path(custom_file or ROOT / "tasks/custom_tasks.jsonl")
    custom = {t["id"]: t for t in _jsonl(custom_path)} if custom_path.exists() else {}
    demo_path = ROOT / "tasks/demo_tasks.jsonl"          # live-demo tasks: outside the trace set, only by id or 'demo'
    demo = {t["id"]: t for t in _jsonl(demo_path)} if demo_path.exists() else {}
    if split == "demo":
        return list(demo.values())
    custom = {**custom, **{i: t for i, t in demo.items() if i in split.split(",")}}
    which, _, part = split.partition("-") if "-" in split else ("both", "", split)
    if part in ("dev", "test"):
        ids = (frozen[part] if which in ("both", "bfcl") else []) + \
              ([i for i, t in custom.items() if t["split"] == part] if which in ("both", "custom") else [])
    else:
        ids = [s.strip() for s in split.split(",") if s.strip()]
    tasks = {t["id"]: t for t in _jsonl(data / TASK_FILE)}
    answers = {a["id"]: a["ground_truth"] for a in _jsonl(data / "possible_answer" / TASK_FILE)}
    missing = [i for i in ids if i not in tasks and i not in custom]
    if missing:
        raise SystemExit(f"unknown task ids: {missing}")
    return [custom[i] if i in custom else {**tasks[i], "ground_truth": answers[i]} for i in ids]


def load_schemas(path=None):
    """BFCL-format schemas for our 30 tools (tasks/tool_schemas.json)."""
    return json.loads(Path(path or ROOT / "tasks/tool_schemas.json").read_text(encoding="utf-8"))


def to_openai_tools(schemas):
    """Convert BFCL types (dict, float, ...) to the JSON-schema types chat templates expect."""
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI

    def conv(node):
        node = dict(node)
        if "type" in node:
            node["type"] = GORILLA_TO_OPENAPI.get(node["type"], node["type"])
        if "properties" in node:
            node["properties"] = {k: conv(v) for k, v in node["properties"].items()}
        if "items" in node:
            node["items"] = conv(node["items"])
        return node

    return [{"type": "function", "function": {"name": s["name"], "description": s["description"],
                                              "parameters": conv(s["parameters"])}} for s in schemas]


def call_string(name, args):
    """BFCL represents calls as Python source, e.g. get_stock_info(symbol='NVDA')."""
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"


def parse_call(call, schemas=None):
    """Answer-key call string -> (name, args dict). BFCL answer keys may pass arguments positionally;
    they are named by the order of the tool's schema properties."""
    import ast
    order = {s["name"]: list(s["parameters"].get("properties", {})) for s in (schemas or load_schemas())}
    node = ast.parse(call, mode="eval").body
    name = node.func.id
    args = {order[name][i]: ast.literal_eval(a) for i, a in enumerate(node.args)}
    args.update({kw.arg: ast.literal_eval(kw.value) for kw in node.keywords})
    return name, args


class Backend:
    """Live BFCL backend instances for one session. BFCL keys instances by name, so each session
    gets a unique name and starts from the task's initial_config."""

    def __init__(self, task, session_key):
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
        self._exec = execute_multi_turn_func_call
        self.task = task
        self.key = session_key
        self.instances = {}

    def run(self, calls):
        results, self.instances = self._exec(func_call_list=calls, initial_config=self.task["initial_config"],
                                             involved_classes=self.task["involved_classes"], model_name=self.key,
                                             test_entry_id=self.task["id"], long_context=True)
        return results

    def final_instances(self):
        """Backend objects after everything executed so far (created if no call ran yet)."""
        if not self.instances:
            self.run([])
        return self.instances


def score(task, model_calls, session_key):
    """model_calls[turn][step] = list of BFCL call strings executed in that step.

    Returns session success from BFCL's official multi_turn_checker, plus per-turn accuracy: each turn
    checked with the same state + response checks, but without stopping at the first failed turn.
    """
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as mtc
    gt = task["ground_truth"]
    padded = model_calls + [[] for _ in range(len(gt) - len(model_calls))]
    official = mtc.multi_turn_checker(padded, gt, task, TEST_CATEGORY, session_key + "_official")

    per_turn, all_model_results = [], []
    for t, gt_turn in enumerate(gt):
        model_instances, turn_results = {}, []
        for step_calls in padded[t]:
            res, model_instances = mtc.execute_multi_turn_func_call(
                step_calls, task["initial_config"], task["involved_classes"], session_key + "_perturn",
                task["id"], long_context=True, is_evaL_run=True)
            turn_results += res
        gt_results, gt_instances = mtc.execute_multi_turn_func_call(
            gt_turn, task["initial_config"], task["involved_classes"], session_key + "_perturn_gt",
            task["id"], long_context=True, is_evaL_run=True)
        all_model_results += turn_results
        if not gt_turn:                       # irrelevance turn: not part of per-turn accuracy
            per_turn.append(None)
            continue
        if not padded[t] or mtc.is_empty_execute_response(padded[t]):
            per_turn.append(False)
            continue
        ok = (mtc.state_checker(model_instances, gt_instances)["valid"]
              and mtc.response_checker(all_model_results, gt_results, t)["valid"])
        per_turn.append(bool(ok))
    return {"session_success": bool(official["valid"]),
            "official_error_type": official.get("error_type"),
            "official_error": official.get("error_message"),
            "per_turn_correct": per_turn}
