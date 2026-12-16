"""Generic tool-output compaction (spec Task 7: tool-output filtering).

The same rules apply to every tool and every task; there are no per-tool or per-task rules.

  S5a  numbers:  any list of more than MAX_NUM numbers -> {n, first 3, last 3, min, max, mean}.
                 Motivation: one long-context get_stock_info output is 31,665 tokens, almost all of it the
                 2,000-element MA(5) / MA(20) arrays (digits tokenize one per token).
  S5b  lists:    (optional, list_cap=N) any other list of more than N items -> its first N-3 items, a marker
                 string with the number omitted, and its last 3 items. Motivation: get_watchlist /
                 get_available_stocks return ~1,000 symbols (~4k tokens) in long-context mode.

Outputs the rules don't change are returned byte-identical, so they cost nothing and change nothing.
Changed outputs are re-serialized as JSON. Only what the model sees is compacted: the backend, scoring and the
raw outputs logged in steps.jsonl are untouched.
"""
import ast
import json

MAX_NUM = 8
LIST_TAIL = 3


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _walk(v, list_cap):
    if isinstance(v, list):
        if len(v) > MAX_NUM and all(_is_num(x) for x in v):
            return {"_summary": f"{len(v)} numbers omitted", "n": len(v), "first": v[:3], "last": v[-3:],
                    "min": min(v), "max": max(v), "mean": round(sum(v) / len(v), 2)}
        if list_cap and len(v) > list_cap:
            head = list_cap - LIST_TAIL
            omitted = len(v) - head - LIST_TAIL
            v = v[:head] + [f"... {omitted} more items omitted (list has {len(v)} items) ..."] + v[-LIST_TAIL:]
        return [_walk(x, list_cap) for x in v]
    if isinstance(v, dict):
        return {k: _walk(x, list_cap) for k, x in v.items()}
    return v


class _EllipsisName(ast.NodeTransformer):
    """Python reprs of lists that contain `...` print it as the bare name `Ellipsis` (BFCL's long-context
    watchlist does), which literal_eval rejects. Map that name back to the `...` constant."""
    def visit_Name(self, node):
        return ast.copy_location(ast.Constant(Ellipsis), node) if node.id == "Ellipsis" else node


def _parse(content):
    try:
        return json.loads(content)
    except (ValueError, TypeError):
        pass
    try:
        return ast.literal_eval(content)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    try:
        tree = _EllipsisName().visit(ast.parse(content, mode="eval"))
        return ast.literal_eval(tree)
    except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
        return None


def compact(content, list_cap=None):
    """Return the text the model sees for one tool output."""
    if not isinstance(content, str):
        return content
    obj = _parse(content)
    if obj is None or not isinstance(obj, (list, dict)):
        return content
    new = _walk(obj, list_cap)
    if new == obj:
        return content            # untouched outputs stay byte-identical
    return json.dumps(new, default=lambda o: "..." if o is Ellipsis else str(o))
