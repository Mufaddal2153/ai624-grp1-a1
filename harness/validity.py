"""Parse tool calls from raw model output and check call validity.

Call validity (spec): well-formed call, to an existing tool, with schema-valid arguments.
Qwen3 emits calls as <tool_call>{"name": ..., "arguments": {...}}</tool_call>.
"""
import json
import re

CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
UNCHECKED = {"any", "Any"}
PY_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def _type_errors(value, schema, path, mapping):
    t = schema.get("type")
    if t in UNCHECKED or t is None:
        return []
    t = mapping.get(t, t)
    expected = PY_TYPES.get(t)
    if expected is None:
        return []
    if isinstance(value, bool) and t in ("integer", "number"):
        return [f"{path}: expected {t}, got boolean"]
    if not isinstance(value, expected):
        return [f"{path}: expected {t}, got {type(value).__name__}"]
    errors = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if t == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors += _type_errors(item, schema["items"], f"{path}[{i}]", mapping)
    if t == "object" and "properties" in schema:
        errors += arg_errors(value, schema, mapping, path + ".")
    return errors


def arg_errors(args, params, mapping, prefix=""):
    props = params.get("properties", {})
    errors = [f"missing required argument {prefix}{r}" for r in params.get("required", []) if r not in args]
    errors += [f"unknown argument {prefix}{k}" for k in args if k not in props]
    for k, v in args.items():
        if k in props:
            errors += _type_errors(v, props[k], prefix + k, mapping)
    return errors


def parse_reply(text, schemas_by_name, mapping):
    """Returns (calls, kind). kind: 'calls' (at least one <tool_call>), or 'answer' (plain text, ends the turn).

    Each call: {raw, name, args, valid, errors}. An opened but unclosed <tool_call> (e.g. ran out of tokens)
    counts as one malformed call.
    """
    blocks = CALL_RE.findall(text)
    calls = []
    for block in blocks:
        call = {"raw": block.strip(), "name": None, "args": None, "valid": False, "errors": []}
        try:
            obj = json.loads(block)
        except json.JSONDecodeError as e:
            call["errors"].append(f"malformed JSON: {e.msg}")
            calls.append(call)
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            call["errors"].append("call is not an object with a string 'name'")
            calls.append(call)
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):            # some models double-encode the arguments
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        call["name"], call["args"] = obj["name"], args
        if not isinstance(args, dict):
            call["errors"].append("'arguments' is not an object")
        elif obj["name"] not in schemas_by_name:
            call["errors"].append(f"unknown tool {obj['name']!r}")
        else:
            call["errors"] += arg_errors(args, schemas_by_name[obj["name"]]["parameters"], mapping)
        call["valid"] = not call["errors"]
        calls.append(call)
    if text.count("<tool_call>") > len(blocks):
        calls.append({"raw": text[text.rfind("<tool_call>"):].strip(), "name": None, "args": None,
                      "valid": False, "errors": ["unclosed <tool_call>"]})
    return calls, ("calls" if calls else "answer")
